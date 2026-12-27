"""Command line: voiceover-cleanup process | merge | modes."""
from __future__ import annotations

import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyloudnorm as pyln

from . import VAD_MODEL, __version__
from .audio_io import (
    WAV_SUBTYPES,
    AudioError,
    SourceAudio,
    read_source,
    require_processable,
    save_result,
    to_mono_48k,
)
from .models import Analysis, ProcessingProfile
from .processor import (
    EPS,
    analyze,
    find_speech,
    highpass,
    normalize,
    source_to_output,
    spectral_denoise,
    speech_gaps,
)


MODES = {
    "dense": "default: denoise, -17 LUFS, tight pauses, breaths in pauses -34 dB",
    "dense-gentle": "dense + gentle mouth click repair",
    "dense-balanced": "dense + stronger mouth click repair",
    "standard": "like dense with longer pauses and breaths at -28 dB",
    "no-cuts": "denoise and loudness only; duration, sample rate and channels are kept",
    "trim-only": "shorten pauses only; the sound of the speech is not processed",
}
SUFFIXES = {"no-cuts": "cleaned-no-cuts", "trim-only": "silence-trimmed"}


def slugify(text: str) -> str:
    text = re.sub(r"[^\w.\-]+", "-", text.lower().replace("_", " "))
    return re.sub(r"-{2,}", "-", text).strip("-.")


def output_paths(name: str, suffix: str, out_dir: Path, sources: list[Path], force: bool) -> tuple[Path, Path]:
    slug = slugify(name)
    if not slug:
        raise AudioError("The result needs a name with letters or digits: pass --name")
    output = out_dir / f"{slug}-{suffix}.wav"
    report = out_dir / f"{slug}-{suffix}-report.json"
    existing = [path for path in (output, report) if path.exists()]
    # samefile also catches hard links and other spellings of the same path.
    if any(path.samefile(source) for path in existing for source in sources):
        raise AudioError("The result would replace a source file; choose another --name or --out-dir")
    if len(existing) == 2 and output.samefile(report):
        raise AudioError(f"{output.name} and {report.name} are links to the same file; choose another --name")
    if existing and not force:
        raise AudioError(
            f"Already exists: {existing[0]}\n"
            "Pick another --name (for example with -v2) or add --force to replace it."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    return output, report


def resolve_source(value: str) -> Path:
    source = Path(value).resolve()
    if not source.is_file():
        raise AudioError(f"File not found: {source}")
    return source


def format_time(seconds: float) -> str:
    # Round first, so 59.96 s becomes 1:00.0 and not 0:60.0.
    minutes, tenths = divmod(round(seconds * 10), 600)
    return f"{minutes}:{tenths / 10:04.1f}"


def audio_stats(audio: np.ndarray, sample_rate: int) -> dict:
    loudness = -np.inf
    if len(audio) >= 0.4 * sample_rate:  # one loudness measurement block
        loudness = float(pyln.Meter(sample_rate).integrated_loudness(audio))
    return {
        "duration_seconds": round(len(audio) / sample_rate, 3),
        "sample_rate": sample_rate,
        "channels": audio.shape[1] if audio.ndim == 2 else 1,
        "integrated_lufs": round(loudness, 2) if np.isfinite(loudness) else None,
        "sample_peak_dbfs": round(float(20 * np.log10(np.max(np.abs(audio)) + EPS)), 2),
        "clipped_samples": int(np.count_nonzero(np.abs(audio) >= 1.0)),
    }


def lead_in_check(analysis: Analysis) -> dict:
    """Verify on the rendered result that the first sound was not cut or attenuated.

    Compares the first 40 ms of the first word in the output with the same samples
    of the processed base before cuts and breath attenuation.
    """
    onset = analysis.speech[0][0]
    output_onset = source_to_output(onset, analysis.rendered.segments)
    window = int(0.040 * 48000)
    source_part = analysis.base[int(onset * 48000) :][:window]
    output_part = analysis.rendered.audio[int(output_onset * 48000) :][:window]
    loss_db = 20 * np.log10(
        (np.sqrt(np.mean(source_part**2)) + EPS) / (np.sqrt(np.mean(output_part**2)) + EPS)
    )
    return {
        "vad_speech_start": round(analysis.vad_speech_start, 3),
        "first_sound_source": round(onset, 3),
        "first_sound_output": round(output_onset, 3),
        "first_40ms_loss_db": round(float(loss_db), 2),
        "first_sound_kept": bool(loss_db < 1.0),
    }


def process_with_cuts(source: SourceAudio, mode: str) -> tuple[np.ndarray, int, str, dict]:
    analysis = analyze(
        to_mono_48k(source), VAD_MODEL, ProcessingProfile.preset(mode),
        progress=lambda text: print(f"  {text}...", flush=True),
    )
    details = {
        "settings": analysis.profile.to_dict(),
        "lead_in": lead_in_check(analysis),
        "edit_counts": dict(Counter(event.kind for event in analysis.events)),
        "edits": [event.to_dict() for event in analysis.events],
        "mouth_cleanup": analysis.repair_report,
    }
    return analysis.rendered.audio, 48000, "PCM_24", details


def process_no_cuts(source: SourceAudio) -> tuple[np.ndarray, int, str, dict]:
    """Denoise, high-pass and loudness only. Keeps source rate, channels and every frame."""
    profile = ProcessingProfile()
    cleaned = np.empty_like(source.samples)
    print("  Removing noise and levelling...", flush=True)
    for channel in range(source.channels):
        denoised = spectral_denoise(
            source.samples[:, channel], profile.denoise_strength, source.sample_rate
        )
        cleaned[:, channel] = highpass(denoised, profile.highpass_hz, source.sample_rate)
    cleaned = normalize(cleaned, profile.target_lufs, profile.peak_dbfs, source.sample_rate)
    settings = {
        key: getattr(profile, key)
        for key in ("denoise_strength", "highpass_hz", "target_lufs", "peak_dbfs")
    }
    return cleaned, source.sample_rate, "PCM_24", {"settings": settings}


def process_trim_only(source: SourceAudio) -> tuple[np.ndarray, int, str, dict]:
    """Shorten pauses only. Outside 4 ms fades at the cuts, samples stay as recorded."""
    profile = ProcessingProfile.preset("standard")
    audio, sample_rate = source.samples, source.sample_rate
    print("  Finding speech...", flush=True)
    speech = find_speech(to_mono_48k(source), VAD_MODEL)

    edits: list[dict] = []
    cuts: list[tuple[int, int]] = []
    for start, stop in speech_gaps(speech, source.duration):
        if stop - start < profile.pause_trigger_seconds:
            continue
        target = profile.pause_target(stop - start)
        left = max(0, min(len(audio), round((start + target / 2) * sample_rate)))
        right = max(left, min(len(audio), round((stop - target / 2) * sample_rate)))
        if right <= left:
            continue
        cuts.append((left, right))
        edits.append({
            "kind": "pause",
            "source_start": round(start, 3),
            "source_end": round(stop, 3),
            "target_duration": target,
        })

    fade = max(1, round(sample_rate * 0.004))
    chunks: list[np.ndarray] = []
    cursor = 0
    for left, right in cuts + [(len(audio), len(audio))]:
        chunk = audio[cursor:left].copy()
        if chunks and len(chunk) >= fade:
            chunk[:fade] *= np.linspace(0.0, 1.0, fade, endpoint=False)[:, None]
        if right < len(audio) and len(chunk) >= fade:
            chunk[-fade:] *= np.linspace(1.0, 0.0, fade, endpoint=False)[:, None]
        chunks.append(chunk)
        cursor = right
    subtype = source.subtype if source.subtype in WAV_SUBTYPES else "PCM_24"
    details = {
        "settings": {
            key: getattr(profile, key)
            for key in (
                "pause_trigger_seconds", "short_pause_target_seconds", "sentence_pause_target_seconds"
            )
        },
        "edit_counts": {"pause": len(edits)},
        "edits": edits,
    }
    return np.concatenate(chunks), sample_rate, subtype, details


def print_summary(report: dict, output: Path, report_path: Path) -> None:
    before, after = report["input"]["duration_seconds"], report["output"]["duration_seconds"]
    stats = report["output"]
    loudness = "not measurable" if stats["integrated_lufs"] is None else f"{stats['integrated_lufs']} LUFS"
    print(f"\nDone:     {output}")
    print(f"Report:   {report_path}")
    print(f"Duration: {format_time(before)} -> {format_time(after)}")
    print(
        f"Loudness: {loudness}, peak {stats['sample_peak_dbfs']} dBFS, "
        f"clipped samples {stats['clipped_samples']}"
    )
    if report.get("edit_counts"):
        print("Edits:    " + ", ".join(f"{kind} {count}" for kind, count in report["edit_counts"].items()))
    if report.get("mouth_cleanup", {}).get("mode", "off") != "off":
        print(f"Clicks:   {report['mouth_cleanup']['repaired_count']} repaired")
    lead = report.get("lead_in")
    if lead:
        at = f"{lead['first_sound_output']:.2f} s"
        if lead["first_sound_kept"]:
            print(f"Start:    first sound kept, at {at}")
        else:
            print(f"WARNING:  first sound at {at} lost {lead['first_40ms_loss_db']} dB, listen to it")
    print(f"Time:     {report['processing_seconds']} s")


def cmd_process(args: argparse.Namespace) -> None:
    source_path = resolve_source(args.source)
    out_dir = Path(args.out_dir) if args.out_dir else source_path.parent
    output, report_path = output_paths(
        args.name or source_path.stem, SUFFIXES.get(args.mode, "cleaned"), out_dir, [source_path], args.force
    )
    started = time.perf_counter()
    print(f"{source_path.name}: mode {args.mode}", flush=True)
    source = read_source(source_path)
    require_processable(source)
    if args.mode in ("no-cuts", "trim-only") and source.channels > 5:
        raise AudioError(f"{args.mode} supports up to 5 channels, this file has {source.channels}")
    if args.mode == "no-cuts":
        audio, sample_rate, subtype, details = process_no_cuts(source)
    elif args.mode == "trim-only":
        audio, sample_rate, subtype, details = process_trim_only(source)
    else:
        audio, sample_rate, subtype, details = process_with_cuts(source, args.mode)
    if not np.isfinite(audio).all():
        raise RuntimeError("Processing produced invalid samples; nothing was written")

    # File names only: a report can be attached to an issue without exposing local paths.
    report = {
        "voiceover_cleanup": __version__,
        "mode": args.mode,
        "input": {
            "file": source_path.name,
            "duration_seconds": round(source.duration, 3),
            "sample_rate": source.sample_rate,
            "channels": source.channels,
        },
        "output": {"file": output.name, "format": subtype, **audio_stats(audio, sample_rate)},
        **details,
    }
    report["processing_seconds"] = round(time.perf_counter() - started, 2)
    save_result(output, audio, sample_rate, subtype, report_path, report, args.force)
    print_summary(report, output, report_path)


def cmd_merge(args: argparse.Namespace) -> None:
    sources = [resolve_source(value) for value in args.inputs]
    out_dir = Path(args.out_dir) if args.out_dir else sources[0].parent
    output, report_path = output_paths(args.name, "merged", out_dir, sources, args.force)
    chunks: list[np.ndarray] = []
    parts: list[dict] = []
    cursor = 0
    for path in sources:
        audio = to_mono_48k(read_source(path))
        chunks.append(audio)
        parts.append({
            "file": path.name,
            "start_seconds": round(cursor / 48000, 3),
            "duration_seconds": round(len(audio) / 48000, 3),
        })
        cursor += len(audio)
    report = {
        "voiceover_cleanup": __version__,
        "mode": "merge",
        "output": {"file": output.name, "duration_seconds": round(cursor / 48000, 3)},
        "parts": parts,
    }
    save_result(output, np.concatenate(chunks), 48000, "PCM_24", report_path, report, args.force)
    print(f"Done:   {output}")
    print(f"Report: {report_path}")
    print(f'Next:   voiceover-cleanup process "{output}" --name {slugify(args.name)}')


def cmd_modes(_: argparse.Namespace) -> None:
    for mode, description in MODES.items():
        print(f"{mode:15} {description}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voiceover-cleanup", description="Clean up a raw voice-over locally.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    output_options = argparse.ArgumentParser(add_help=False)
    output_options.add_argument("--out-dir", help="where to write the result (default: next to the source)")
    output_options.add_argument("--force", action="store_true", help="replace an existing result")

    process = commands.add_parser("process", parents=[output_options], help="clean one recording")
    process.add_argument("source")
    process.add_argument("--mode", choices=MODES, default="dense")
    process.add_argument("--name", help="name of the result (default: from the source file)")
    process.set_defaults(handler=cmd_process)

    merge = commands.add_parser("merge", parents=[output_options], help="join parts into one WAV")
    merge.add_argument("--name", required=True)
    merge.add_argument("inputs", nargs="+")
    merge.set_defaults(handler=cmd_merge)

    modes = commands.add_parser("modes", help="list the modes")
    modes.set_defaults(handler=cmd_modes)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # File names may not fit a legacy Windows console encoding.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except AudioError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
