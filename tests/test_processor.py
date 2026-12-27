import numpy as np
import pytest

from voiceover_cleanup.declick import repair_clicks
from voiceover_cleanup.models import EditEvent
from voiceover_cleanup.processor import output_to_source, refine_first_onset, render, source_to_output
from synth import RATE, speech_with_pauses


def test_render_shortens_a_pause_and_maps_time():
    base = np.ones(3 * RATE, dtype=np.float32)
    event = EditEvent("pause", 1.0, 2.0, target_duration=0.4)
    result = render(base, [event])
    assert len(result.audio) == pytest.approx(2.4 * RATE, abs=2)
    assert source_to_output(2.5, result.segments) == pytest.approx(1.9, abs=1e-3)
    assert output_to_source(1.9, result.segments) == pytest.approx(2.5, abs=1e-3)


def test_first_onset_moves_back_to_a_soft_consonant():
    rng = np.random.default_rng(0)
    audio = 0.0005 * rng.normal(size=2 * RATE)
    audio[int(0.90 * RATE) : int(1.0 * RATE)] += 0.01 * rng.normal(size=int(0.1 * RATE))
    audio[RATE:] += 0.1 * rng.normal(size=RATE)
    speech = refine_first_onset(audio.astype(np.float32), [(1.0, 2.0)])
    assert speech[0][0] == pytest.approx(0.90, abs=0.011)


def test_click_repair_removes_a_click_and_leaves_the_rest():
    audio = speech_with_pauses(noise_level=0.0002)
    clicked = audio.copy()
    position = int(1.65 * RATE)  # inside the first phrase
    clicked[position : position + 4] += np.array([0.12, -0.12, 0.1, -0.08], dtype=np.float32)
    repaired, report = repair_clicks(clicked, "balanced")
    window = slice(position, position + 4)
    assert report["repaired_count"] >= 1
    assert np.abs(repaired[window] - audio[window]).max() < 0.5 * np.abs(clicked[window] - audio[window]).max()
    assert len(repaired) == len(clicked)
    assert report["changed_samples"] < 0.02 * len(clicked)
