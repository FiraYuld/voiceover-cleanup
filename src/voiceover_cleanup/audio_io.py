from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy import signal


# Sample formats that survive a round trip into a WAV file unchanged.
WAV_SUBTYPES = {"PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"}


class AudioError(Exception):
    """A problem with the input that the user can understand and fix."""


@dataclass
class SourceAudio:
    samples: np.ndarray  # (frames, channels), float32
    sample_rate: int
    subtype: str

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate

    @property
    def channels(self) -> int:
        return self.samples.shape[1]


def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio.astype(np.float32, copy=False)
    divisor = int(np.gcd(source_rate, target_rate))
    return signal.resample_poly(
        audio, target_rate // divisor, source_rate // divisor
    ).astype(np.float32)


def _decode_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory(prefix="voiceover_cleanup_") as temp_dir:
        decoded = Path(temp_dir) / "decoded.wav"
        completed = subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
                "-map", "0:a:0", "-c:a", "pcm_f32le", str(decoded),
            ],
            capture_output=True, stdin=subprocess.DEVNULL, check=False,
        )
        if completed.returncode != 0:
            lines = completed.stderr.decode("utf-8", errors="replace").strip().splitlines()
            raise AudioError(f"Cannot read audio from {path.name}: {lines[-1] if lines else 'unknown error'}")
        return sf.read(decoded, dtype="float32", always_2d=True)


def read_source(path: Path) -> SourceAudio:
    """Read a file with its own rate and channels; anything FFmpeg can decode works."""
    try:
        subtype = sf.info(path).subtype
        samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        subtype = "compressed"
        samples, sample_rate = _decode_with_ffmpeg(path)
    if not len(samples):
        raise AudioError(f"{path.name} contains no audio")
    if not np.isfinite(samples).all():
        raise AudioError(f"{path.name} contains invalid samples (NaN or Inf)")
    return SourceAudio(samples, sample_rate, subtype)


def require_processable(source: SourceAudio) -> None:
    if source.duration < 0.5:
        raise AudioError("The recording is too short: at least 0.5 s of audio is needed")
    if not source.samples.any():
        raise AudioError("The recording is completely silent")


def to_mono_48k(source: SourceAudio) -> np.ndarray:
    mono = np.mean(source.samples, axis=1).astype(np.float32)
    return _resample(mono, source.sample_rate, 48000)


def save_result(
    output: Path, audio: np.ndarray, sample_rate: int, subtype: str,
    report_path: Path, report: dict, force: bool,
) -> None:
    """Write the WAV and its report.

    Without force this never replaces a file, even one that another process created
    after the first check.
    """
    mode = "wb" if force else "xb"
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        with open(output, mode) as file:
            sf.write(file, audio, sample_rate, subtype=subtype, format="WAV")
        with open(report_path, mode) as file:
            file.write(text.encode("utf-8"))
    except FileExistsError as error:
        raise AudioError(f"Already exists: {error.filename}") from None
