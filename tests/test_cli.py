from __future__ import annotations

import json
import os
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
import pytest
import soundfile as sf

from voiceover_cleanup.audio_io import read_source, to_mono_48k
from voiceover_cleanup.cli import MODES, SUFFIXES, format_time, main
from synth import RATE, speech_with_pauses


@pytest.fixture(scope="session")
def voice() -> np.ndarray:
    return speech_with_pauses()


@pytest.fixture
def recording(tmp_path, voice):
    path = tmp_path / "raw.wav"
    sf.write(path, voice, RATE, subtype="PCM_24")
    return path


def convert(source, extension):
    target = source.with_suffix(extension)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(source), str(target)]
    subprocess.run(command, check=True)
    return target


def result(source, mode, name="raw"):
    stem = f"{name}-{SUFFIXES.get(mode, 'cleaned')}"
    report = json.loads((source.parent / f"{stem}-report.json").read_text(encoding="utf-8"))
    audio, rate = sf.read(source.parent / f"{stem}.wav", always_2d=True)
    return report, audio, rate


@pytest.mark.parametrize("mode", MODES)
def test_every_mode(recording, voice, mode):
    before = recording.read_bytes()
    assert main(["process", str(recording), "--mode", mode]) == 0
    assert recording.read_bytes() == before
    report, audio, rate = result(recording, mode)
    assert rate == RATE and np.isfinite(audio).all()
    assert report["output"]["clipped_samples"] == 0
    if mode == "no-cuts":
        assert len(audio) == len(voice)
    else:
        assert report["edit_counts"]["pause"] == 4
        assert len(audio) < len(voice) - 1.5 * RATE
    if mode != "trim-only":
        assert report["output"]["integrated_lufs"] == pytest.approx(-17, abs=0.6)
        assert report["output"]["sample_peak_dbfs"] <= -1.1
    if "lead_in" in report:
        assert report["lead_in"]["first_sound_kept"]


def test_dense_keeps_every_phrase_and_shortens_pauses(recording):
    main(["process", str(recording)])
    report, audio, _ = result(recording, "dense")
    frames = audio[: len(audio) // 480 * 480, 0].reshape(-1, 480)
    loud = np.sqrt(np.mean(frames**2, axis=1)) > 0.02
    padded = np.concatenate([[False], loud, [False]])
    starts, stops = np.flatnonzero(padded[1:] & ~padded[:-1]), np.flatnonzero(padded[:-1] & ~padded[1:])
    long_gaps = [(b - a) / 100 for a, b in zip(stops[:-1], starts[1:]) if b - a >= 15]
    assert len(long_gaps) == 2  # three phrases
    assert max(long_gaps) < 0.6


@pytest.mark.parametrize("extension", [".mp3", ".m4a", ".flac", ".ogg"])
@pytest.mark.parametrize("mode", ["dense", "no-cuts", "trim-only"])
def test_compressed_formats(recording, extension, mode):
    source = convert(recording, extension)
    assert main(["process", str(source), "--mode", mode]) == 0
    report, audio, _ = result(source, mode)
    assert report["input"]["file"] == source.name
    assert len(audio) > 3 * RATE


@pytest.mark.parametrize("mode", ["no-cuts", "trim-only"])
def test_stereo_44100_format_is_kept(tmp_path, voice, mode):
    path = tmp_path / "raw.wav"
    sf.write(path, np.column_stack([voice, voice * 0.5]), 44100, subtype="PCM_16")
    assert main(["process", str(path), "--mode", mode]) == 0
    _, audio, rate = result(path, mode)
    assert rate == 44100 and audio.shape[1] == 2


@pytest.mark.parametrize("mode", ["dense", "trim-only"])
def test_no_speech_is_an_error_not_an_empty_result(tmp_path, capsys, mode):
    path = tmp_path / "noise.wav"
    sf.write(path, 0.01 * np.random.default_rng(1).normal(size=3 * RATE), RATE)
    assert main(["process", str(path), "--mode", mode]) == 1
    assert "No speech" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("seconds, level, message", [(0, 0, "no audio"), (0.2, 0.1, "too short"), (2, 0, "silent")])
def test_unusable_input(tmp_path, capsys, seconds, level, message):
    path = tmp_path / "bad.wav"
    sf.write(path, np.full(int(seconds * RATE), float(level)), RATE)
    assert main(["process", str(path), "--mode", "no-cuts"]) == 1
    assert message in capsys.readouterr().err


def test_not_audio(tmp_path, capsys):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    assert main(["process", str(path)]) == 1
    assert "Cannot read audio" in capsys.readouterr().err


def test_existing_result_needs_force(recording, capsys):
    arguments = ["process", str(recording), "--mode", "no-cuts"]
    assert main(arguments) == 0
    assert main(arguments) == 1
    assert "Already exists" in capsys.readouterr().err
    assert main([*arguments, "--force"]) == 0


def test_merge_never_replaces_a_part(recording, voice):
    assert main(["merge", "--name", "raw", str(recording), str(recording)]) == 0
    merged = recording.with_name("raw-merged.wav")
    assert sf.info(merged).frames == 2 * len(voice)
    assert main(["merge", "--name", "raw", "--force", str(merged), str(recording)]) == 1
    assert sf.info(merged).frames == 2 * len(voice)


@pytest.mark.parametrize("suffix", ["cleaned-no-cuts.wav", "cleaned-no-cuts-report.json"])
def test_force_never_replaces_the_source_through_a_hard_link(recording, capsys, suffix):
    before = recording.read_bytes()
    os.link(recording, recording.with_name(f"take-{suffix}"))
    arguments = ["process", str(recording), "--mode", "no-cuts", "--name", "take", "--force"]
    assert main(arguments) == 1
    assert "replace a source" in capsys.readouterr().err
    assert recording.read_bytes() == before


def test_force_refuses_a_result_and_report_that_are_one_file(recording, capsys):
    output = recording.with_name("take-cleaned-no-cuts.wav")
    output.write_bytes(b"old")
    os.link(output, recording.with_name("take-cleaned-no-cuts-report.json"))
    assert main(["process", str(recording), "--mode", "no-cuts", "--name", "take", "--force"]) == 1
    assert "same file" in capsys.readouterr().err


def test_parallel_runs_do_not_replace_each_other(recording):
    command = [sys.executable, "-m", "voiceover_cleanup", "process", str(recording), "--mode", "no-cuts", "--name", "same"]
    runs = [subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) for _ in range(2)]
    errors = [run.communicate(timeout=60)[1].decode("utf-8") for run in runs]
    assert sorted(run.returncode for run in runs) == [0, 1]
    assert "Already exists" in "".join(errors)


def test_merge_accepts_short_and_silent_parts(tmp_path, recording, voice):
    short, silent = tmp_path / "short.wav", tmp_path / "silent.wav"
    sf.write(short, voice[: RATE // 4], RATE)
    sf.write(silent, np.zeros(RATE), RATE)
    assert main(["merge", "--name", "all", str(recording), str(short), str(silent)]) == 0
    assert sf.info(tmp_path / "all-merged.wav").frames == len(voice) + RATE // 4 + RATE


def test_six_channels(tmp_path, voice, capsys):
    path = tmp_path / "six.wav"
    sf.write(path, np.repeat(voice[:, None], 6, axis=1), RATE)
    assert main(["process", str(path), "--mode", "trim-only"]) == 1
    assert "up to 5 channels" in capsys.readouterr().err
    assert main(["process", str(path)]) == 0


def test_stereo_is_mixed_the_same_way_in_every_format(tmp_path, voice):
    path = tmp_path / "stereo.wav"
    sf.write(path, np.column_stack([voice, voice]), RATE)
    wav, m4a = (to_mono_48k(read_source(item)) for item in (path, convert(path, ".m4a")))
    assert np.std(m4a) == pytest.approx(np.std(wav), rel=0.03)


def test_non_latin_file_name(recording):
    source = recording.rename(recording.with_name("Озвучка (дубль 2).wav"))
    assert main(["process", str(source), "--mode", "no-cuts"]) == 0
    assert (source.parent / "озвучка-дубль-2-cleaned-no-cuts.wav").exists()


def test_format_time():
    assert [format_time(value) for value in (0, 59.96, 125.5)] == ["0:00.0", "1:00.0", "2:05.5"]
