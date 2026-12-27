from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
import pyloudnorm as pyln
from scipy import ndimage, signal

from .audio_io import AudioError
from .declick import repair_clicks
from .models import Analysis, EditEvent, ProcessingProfile, RenderResult, TimelineSegment


EPS = 1e-12


def _regions(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.pad(mask.astype(np.int8), (1, 1))))
    return list(zip(edges[::2], edges[1::2]))


class SileroVad:
    def __init__(self, model_path: str | Path) -> None:
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"], sess_options=options
        )

    def probabilities(self, audio_48k: np.ndarray) -> np.ndarray:
        audio_16k = signal.resample_poly(audio_48k, 1, 3).astype(np.float32)
        chunk_size, context_size = 512, 64
        padded = np.pad(audio_16k, (0, (-len(audio_16k)) % chunk_size))
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, context_size), dtype=np.float32)
        result = np.empty(len(padded) // chunk_size, dtype=np.float32)
        for number, offset in enumerate(range(0, len(padded), chunk_size)):
            chunk = padded[offset : offset + chunk_size][None, :]
            model_input = np.concatenate([context, chunk], axis=1)
            output, state = self.session.run(
                None,
                {
                    "input": model_input,
                    "state": state,
                    "sr": np.array(16000, dtype=np.int64),
                },
            )
            result[number] = output[0, 0]
            context = model_input[:, -context_size:]
        return result


def speech_regions(probabilities: np.ndarray, threshold: float = 0.38) -> list[tuple[float, float]]:
    mask = probabilities >= threshold
    mask = ndimage.binary_closing(mask, structure=np.ones(4, dtype=bool))
    mask = ndimage.binary_opening(mask, structure=np.ones(3, dtype=bool))
    return [
        (start * 0.032, stop * 0.032)
        for start, stop in _regions(mask)
        if (stop - start) * 0.032 >= 0.12
    ]


def refine_first_onset(
    audio: np.ndarray, speech: list[tuple[float, float]], max_shift: float = 0.25,
) -> list[tuple[float, float]]:
    """Move the first speech start back to the actual first sound.

    VAD works in 32 ms steps and is late on soft initial consonants (s, sh, f, h), so
    the leading pause cut and its attenuation would eat the start of the first word.
    Walk back over 5 ms frames that stay above the local pre-speech noise level.
    """
    if not speech or speech[0][0] < 0.15:
        return speech
    hop = 240
    vad_frame = int(speech[0][0] / 0.005)
    usable = min(len(audio), (vad_frame + 1) * hop) // hop * hop
    frames = audio[:usable].reshape(-1, hop)
    levels = 20 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + EPS)
    noise = levels[max(0, vad_frame - 120) : vad_frame - 20]
    if len(noise) < 10:
        return speech
    threshold = float(np.percentile(noise, 90)) + 6.0
    lowest = max(0, vad_frame - int(max_shift / 0.005))
    onset, index, quiet_run = vad_frame, min(vad_frame, len(levels) - 1), 0
    while index > lowest and quiet_run <= 2:
        index -= 1
        if levels[index] >= threshold:
            onset, quiet_run = index, 0
        else:
            quiet_run += 1
    start = onset * 0.005
    if start >= speech[0][0]:
        return speech
    return [(start, speech[0][1]), *speech[1:]]


def speech_gaps(speech: list[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    cursor = 0.0
    for start, stop in speech:
        if start > cursor:
            result.append((cursor, start))
        cursor = max(cursor, stop)
    if cursor < duration:
        result.append((cursor, duration))
    return result


def spectral_denoise(audio: np.ndarray, strength: str, sample_rate: int = 48000) -> np.ndarray:
    subtraction, floor_db = (2.15, -24.0) if strength == "strong" else (1.25, -15.0)
    _, _, spectrum = signal.stft(
        audio,
        fs=sample_rate,
        window="hann",
        nperseg=2048,
        noverlap=1536,
        boundary="zeros",
        padded=True,
    )
    power = np.abs(spectrum) ** 2
    frame_power = np.mean(power, axis=0)
    quiet = power[:, frame_power <= np.percentile(frame_power, 18)]
    noise_power = np.median(quiet, axis=1, keepdims=True) + EPS
    gain = np.sqrt(np.maximum(power - subtraction * noise_power, 0.0) / (power + EPS))
    gain = np.maximum(gain, 10 ** (floor_db / 20))
    gain = ndimage.uniform_filter(gain, size=(5, 5), mode="nearest")
    _, restored = signal.istft(
        spectrum * gain,
        fs=sample_rate,
        window="hann",
        nperseg=2048,
        noverlap=1536,
        input_onesided=True,
        boundary=True,
    )
    if len(restored) < len(audio):
        restored = np.pad(restored, (0, len(audio) - len(restored)))
    return restored[: len(audio)].astype(np.float32)


def _lookahead_limit(audio: np.ndarray, peak_dbfs: float, sample_rate: int = 48000) -> np.ndarray:
    """Peak limiter for mono (n,) or multichannel (n, channels) audio; channels share one gain."""
    ceiling = 10 ** (peak_dbfs / 20)
    lookahead = max(1, round(sample_rate * 0.010))
    peak = np.max(np.abs(audio), axis=1) if audio.ndim == 2 else np.abs(audio)
    future = ndimage.maximum_filter1d(peak, size=lookahead * 2 + 1, mode="nearest")
    desired = np.minimum(1.0, ceiling / (future + EPS))
    release = math.exp(-1.0 / (0.090 * sample_rate))
    gain = np.empty_like(desired)
    previous = 1.0
    for index, value in enumerate(desired):
        previous = float(value) if value < previous else release * previous + (1 - release) * float(value)
        gain[index] = previous
    if audio.ndim == 2:
        gain = gain[:, None]
    return (audio * gain).astype(np.float32)


def highpass(audio: np.ndarray, cutoff_hz: float, sample_rate: int = 48000) -> np.ndarray:
    sos = signal.butter(3, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    return signal.sosfiltfilt(sos, audio).astype(np.float32)


def normalize(
    audio: np.ndarray, target_lufs: float, peak_dbfs: float, sample_rate: int = 48000,
) -> np.ndarray:
    meter = pyln.Meter(sample_rate)
    result = audio.copy()
    for _ in range(2):
        current = float(meter.integrated_loudness(result))
        if not np.isfinite(current):
            break
        result *= 10 ** ((target_lufs - current) / 20)
        result = _lookahead_limit(result, peak_dbfs, sample_rate)
    return result


def prepare_base(audio: np.ndarray, profile: ProcessingProfile) -> tuple[np.ndarray, dict]:
    result = spectral_denoise(audio, profile.denoise_strength)
    result = highpass(result, profile.highpass_hz)
    result, repair_report = repair_clicks(result, profile.mouth_cleanup)
    return normalize(result, profile.target_lufs, profile.peak_dbfs), repair_report


def detect_events(
    base: np.ndarray, speech: list[tuple[float, float]], profile: ProcessingProfile,
) -> list[EditEvent]:
    events: list[EditEvent] = []
    for start, stop in speech_gaps(speech, len(base) / 48000):
        gap = stop - start
        if gap >= profile.pause_trigger_seconds:
            events.append(EditEvent("pause", start, stop, target_duration=profile.pause_target(gap)))
        # Leave 45 ms next to the words so their edges are never attenuated.
        left, right = start + 0.045, stop - 0.045
        if gap >= 0.09 and right > left:
            events.append(
                EditEvent("breath_or_noise", left, right, gain_db=profile.non_speech_gain_db)
            )

    # Second pass: look for pauses that VAD missed in the already edited audio,
    # then map them back to the source timeline.
    preliminary = render(base, events)
    hop = 480
    usable = len(preliminary.audio) // hop * hop
    frames = preliminary.audio[:usable].reshape(-1, hop)
    levels = 20 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + EPS)
    threshold = min(-42.0, float(np.percentile(levels, 75)) - 24.0)
    quiet = ndimage.binary_closing(levels < threshold, structure=np.ones(3, dtype=bool))
    for start_frame, stop_frame in _regions(quiet):
        output_start, output_stop = start_frame * 0.01, stop_frame * 0.01
        if output_stop - output_start < profile.pause_trigger_seconds:
            continue
        start = output_to_source(output_start, preliminary.segments)
        stop = output_to_source(output_stop, preliminary.segments)
        if stop > start:
            events.append(
                EditEvent(
                    "inner_pause", start, stop,
                    target_duration=profile.inner_pause_target_seconds,
                )
            )
    return sorted(events, key=lambda item: (item.source_start, item.kind))


def _gain_envelope(length: int, events: list[EditEvent]) -> np.ndarray:
    envelope = np.ones(length, dtype=np.float32)
    fade = 1200
    for event in events:
        if event.gain_db is None:
            continue
        left = max(0, min(length, int(event.source_start * 48000)))
        right = max(left, min(length, int(event.source_end * 48000)))
        gain = 10 ** (event.gain_db / 20)
        inner_left, inner_right = min(right, left + fade), max(left, right - fade)
        if inner_left > left:
            envelope[left:inner_left] = np.minimum(
                envelope[left:inner_left], np.linspace(1, gain, inner_left - left, endpoint=False)
            )
        envelope[inner_left:inner_right] = np.minimum(envelope[inner_left:inner_right], gain)
        if right > inner_right:
            envelope[inner_right:right] = np.minimum(
                envelope[inner_right:right], np.linspace(gain, 1, right - inner_right, endpoint=False)
            )
    return envelope


def render(base: np.ndarray, events: list[EditEvent]) -> RenderResult:
    working = (base * _gain_envelope(len(base), events)).astype(np.float32)
    cuts: list[tuple[int, int]] = []
    for event in events:
        if event.target_duration is None:
            continue
        start = max(0, int(event.source_start * 48000))
        stop = min(len(working), int(event.source_end * 48000))
        duration_samples = stop - start
        keep = max(0, int(event.target_duration * 48000))
        if duration_samples <= keep:
            continue
        cuts.append((start + keep // 2, stop - (keep - keep // 2)))
    cuts.sort()
    merged: list[tuple[int, int]] = []
    for start, stop in cuts:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))

    chunks: list[np.ndarray] = []
    segments: list[TimelineSegment] = []
    cursor = 0
    output_cursor = 0
    fade = 144
    for start, stop in merged + [(len(working), len(working))]:
        chunk = working[cursor:start].copy()
        if chunks and len(chunk) >= fade:
            chunk[:fade] *= np.linspace(0, 1, fade, endpoint=False)
        if stop < len(working) and len(chunk) >= fade:
            chunk[-fade:] *= np.linspace(1, 0, fade, endpoint=False)
        chunks.append(chunk)
        segment_duration = len(chunk) / 48000
        segments.append(
            TimelineSegment(
                cursor / 48000,
                start / 48000,
                output_cursor / 48000,
                output_cursor / 48000 + segment_duration,
            )
        )
        output_cursor += len(chunk)
        cursor = stop
    output = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
    for event in events:
        event.output_start = source_to_output(event.source_start, segments)
        event.output_end = source_to_output(event.source_end, segments)
    return RenderResult(output, segments)


def source_to_output(source_time: float, segments: list[TimelineSegment]) -> float:
    for segment in segments:
        if segment.source_start <= source_time <= segment.source_end:
            return segment.output_start + (source_time - segment.source_start)
    earlier = [segment for segment in segments if segment.source_end < source_time]
    return earlier[-1].output_end if earlier else 0.0


def output_to_source(output_time: float, segments: list[TimelineSegment]) -> float:
    for segment in segments:
        if segment.output_start <= output_time <= segment.output_end:
            return segment.source_start + (output_time - segment.output_start)
    return segments[-1].source_end if segments else 0.0


def find_speech(audio_48k: np.ndarray, model_path: str | Path) -> list[tuple[float, float]]:
    speech = speech_regions(SileroVad(model_path).probabilities(audio_48k))
    if not speech:
        raise AudioError(
            "No speech was found, so pauses cannot be cut safely. "
            "Check the file, or use --mode no-cuts to only denoise and level it."
        )
    return speech


def analyze(
    audio: np.ndarray,
    model_path: str | Path,
    profile: ProcessingProfile,
    progress: Callable[[str], None] = lambda text: None,
) -> Analysis:
    progress("Finding speech")
    speech = find_speech(audio, model_path)
    vad_speech_start = speech[0][0]
    progress("Removing noise and levelling")
    base, repair_report = prepare_base(audio, profile)
    speech = refine_first_onset(base, speech)
    progress("Shortening pauses")
    events = detect_events(base, speech, profile)
    rendered = render(base, events)
    return Analysis(profile, base, speech, vad_speech_start, events, rendered, repair_report)
