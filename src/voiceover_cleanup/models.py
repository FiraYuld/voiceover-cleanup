from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ProcessingProfile:
    """Settings of the modes that cut pauses. The defaults are the "dense" mode."""

    target_lufs: float = -17.0
    peak_dbfs: float = -1.2
    highpass_hz: float = 135.0
    denoise_strength: str = "strong"
    non_speech_gain_db: float = -34.0
    pause_trigger_seconds: float = 0.42
    inner_pause_target_seconds: float = 0.22
    short_pause_target_seconds: float = 0.26
    sentence_pause_target_seconds: float = 0.40
    mouth_cleanup: str = "off"

    def to_dict(self) -> dict:
        return asdict(self)

    def pause_target(self, gap_seconds: float) -> float:
        """Long gaps are treated as sentence breaks and keep more air."""
        if gap_seconds < 0.95:
            return self.short_pause_target_seconds
        return self.sentence_pause_target_seconds

    @classmethod
    def preset(cls, mode: str) -> "ProcessingProfile":
        if mode == "dense":
            return cls()
        if mode in ("dense-gentle", "dense-balanced"):
            return cls(mouth_cleanup=mode.removeprefix("dense-"))
        if mode == "standard":
            return cls(
                non_speech_gain_db=-28.0,
                pause_trigger_seconds=0.50,
                inner_pause_target_seconds=0.27,
                short_pause_target_seconds=0.30,
                sentence_pause_target_seconds=0.48,
            )
        raise ValueError(f"Unknown processing mode: {mode}")


@dataclass
class EditEvent:
    """One edit on the source timeline: a shortened pause or an attenuated noise."""

    kind: str
    source_start: float
    source_end: float
    gain_db: float | None = None
    target_duration: float | None = None
    output_start: float | None = None
    output_end: float | None = None

    def to_dict(self) -> dict:
        return {
            key: round(value, 3) if isinstance(value, float) else value
            for key, value in asdict(self).items()
            if value is not None
        }


@dataclass
class TimelineSegment:
    source_start: float
    source_end: float
    output_start: float
    output_end: float


@dataclass
class RenderResult:
    audio: np.ndarray
    segments: list[TimelineSegment]


@dataclass
class Analysis:
    profile: ProcessingProfile
    base: np.ndarray
    speech: list[tuple[float, float]]
    vad_speech_start: float
    events: list[EditEvent]
    rendered: RenderResult
    repair_report: dict
