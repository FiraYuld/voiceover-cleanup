"""Opt-in impulse repair. This is not a semantic mouth-noise classifier."""
from __future__ import annotations

import subprocess

import imageio_ffmpeg
import numpy as np
from scipy import ndimage


RATE = 48000
PRESETS = {
    "gentle": {"threshold": 5.0, "mix": 0.75, "max_ms": 6.0, "max_energy_ratio": 0.25},
    "balanced": {"threshold": 3.0, "mix": 1.0, "max_ms": 12.0, "max_energy_ratio": 0.45},
}


def _regions(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.pad(mask.astype(np.int8), (1, 1))))
    return list(zip(edges[::2], edges[1::2]))


def repair_clicks(
    audio: np.ndarray, mode: str = "gentle",
) -> tuple[np.ndarray, dict]:
    """Repair impulses without changing length; keep rejected regions untouched.

    Limits on repair duration and removed energy keep speech intact; there is no
    phoneme recognition behind them.
    Overlap-save prevents FFmpeg from modifying all samples through overlap-add.
    """
    if mode not in ("off", *PRESETS):
        raise ValueError(f"Unknown mouth cleanup mode: {mode}")
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("De-click expects finite mono audio at 48 kHz")
    report = {"mode": mode, "repaired_regions": [], "rejected_regions": 0,
              "repaired_count": 0, "negligible_regions": 0,
              "changed_samples": 0}
    if mode == "off" or len(audio) < RATE // 10 or not np.any(audio):
        return audio.copy(), report
    settings = PRESETS[mode]
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0",
        "-af", f"adeclick=w=55:o=75:a=2:t={settings['threshold']}:b=2:m=s",
        "-f", "f32le", "-c:a", "pcm_f32le", "pipe:1",
    ]
    # Bound memory and filter run time; discard context instead of crossfading.
    candidate = np.empty_like(audio)
    block, context = RATE * 8, int(RATE * 0.15)
    for start in range(0, len(audio), block):
        stop = min(len(audio), start + block)
        left, right = max(0, start - context), min(len(audio), stop + context)
        completed = subprocess.run(
            command, input=audio[left:right].astype("<f4").tobytes(),
            capture_output=True, timeout=120, check=False,
        )
        if completed.returncode:
            raise RuntimeError(completed.stderr.decode("utf-8", errors="replace"))
        repaired = np.frombuffer(completed.stdout, dtype="<f4")
        if len(repaired) != right - left or not np.isfinite(repaired).all():
            raise RuntimeError("De-click produced invalid samples or changed duration")
        candidate[start:stop] = repaired[start - left:stop - left]

    difference = audio - candidate
    # Ignore floating point round-off; close sub-millisecond holes in one repair.
    significant = np.abs(difference) > max(2e-7, float(np.max(np.abs(audio))) * 2e-6)
    grouped = ndimage.binary_closing(significant, structure=np.ones(25, dtype=bool))
    grouped |= significant
    output = audio.copy()
    for left, right in _regions(grouped):
        width = right - left
        context_left, context_right = max(0, left - 480), min(len(audio), right + 480)
        local = audio[context_left:context_right]
        removed = difference[left:right]
        energy_ratio = float(np.sum(removed.astype(np.float64) ** 2) /
                             (np.sum(local.astype(np.float64) ** 2) + 1e-12))
        # Do not "repair" tiny numeric/filter residuals or inflate click counts.
        if energy_ratio < 1e-4:
            report["negligible_regions"] += 1
            continue
        if (width > settings["max_ms"] * RATE / 1000 or
                energy_ratio > settings["max_energy_ratio"]):
            report["rejected_regions"] += 1
            continue
        # Apply only the residual at actual changed samples. No broad muting.
        output[left:right] -= settings["mix"] * removed
        report["repaired_regions"].append({
            "start": round(left / RATE, 6), "end": round(right / RATE, 6),
            "local_energy_ratio": round(energy_ratio, 5),
        })
    report["changed_samples"] = int(np.count_nonzero(output != audio))
    report["repaired_count"] = len(report["repaired_regions"])
    report["max_repair_ms"] = settings["max_ms"]
    return output, report
