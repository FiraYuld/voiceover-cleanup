"""Speech-like test signal: no recorded voice, so nothing to license or leak."""
from __future__ import annotations

import numpy as np
from scipy import signal

RATE = 48000
# (F1, F2, F3) of a, i, u, e, o
VOWELS = [(730, 1090, 2440), (300, 2300, 3000), (320, 870, 2240), (530, 1840, 2480), (570, 840, 2410)]


def _syllable(rng: np.random.Generator, vowel: tuple[int, int, int], seconds: float) -> np.ndarray:
    count = int(seconds * RATE)
    pitch = np.linspace(135, 110, count) * (1 + 0.01 * rng.normal())
    phase = np.cumsum(pitch) / RATE
    source = -np.diff(np.floor(phase), prepend=0) + 0.004 * rng.normal(size=count)
    source = signal.lfilter([1], [1, -0.96], source)
    voice = source
    for formant, bandwidth in zip(vowel, (80, 110, 160)):
        radius = np.exp(-np.pi * bandwidth / RATE)
        poles = [1, -2 * radius * np.cos(2 * np.pi * formant / RATE), radius**2]
        voice = signal.lfilter([sum(poles)], poles, voice)
    voice = np.diff(voice, prepend=0)
    voice /= np.max(np.abs(voice))
    edge = int(0.03 * RATE)
    envelope = np.ones(count)
    envelope[:edge] = np.linspace(0, 1, edge)
    envelope[-edge:] = np.linspace(1, 0, edge)
    noise = signal.sosfilt(
        signal.butter(4, [3500, 9000], "bandpass", fs=RATE, output="sos"), rng.normal(size=int(0.07 * RATE))
    )
    return np.concatenate([0.25 * noise / np.max(np.abs(noise)), voice * envelope])


def speech_with_pauses(
    pauses: tuple[float, ...] = (0.8, 1.5, 0.7, 1.0), noise_level: float = 0.002, seed: int = 7,
) -> np.ndarray:
    """Phrases of syllables separated by (and surrounded with) the given pauses, plus steady noise."""
    rng = np.random.default_rng(seed)
    parts = [np.zeros(int(pauses[0] * RATE))]
    for pause in pauses[1:]:
        for _ in range(9):
            parts.append(_syllable(rng, VOWELS[rng.integers(len(VOWELS))], rng.uniform(0.11, 0.2)))
        parts.append(np.zeros(int(pause * RATE)))
    audio = 0.3 * np.concatenate(parts)
    return (audio + noise_level * rng.normal(size=len(audio))).astype(np.float32)
