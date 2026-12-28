# Third-party components

## Included in this repository

**Silero VAD v6.2.1**, `src/voiceover_cleanup/silero_vad.onnx`, unmodified. MIT License,
Copyright (c) 2020-present Silero Team. Full text: `src/voiceover_cleanup/silero_vad.LICENSE`.
Source: https://github.com/snakers4/silero-vad

SHA-256: `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`

**Demo voice**, in `docs/demo.mp4`. An excerpt from a public-domain [LibriVox](https://librivox.org) recording:
*The Daughter of the Commandant* by Alexander Pushkin, chapter 1, read by Kevin Davidson. The noise and the longer
pauses were added for the demo. Source: https://archive.org/details/daughter_commandant_kd

## Installed as dependencies, not redistributed here

| Component | License |
|---|---|
| [NumPy](https://numpy.org), [SciPy](https://scipy.org) | BSD-3-Clause |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT |
| [pyloudnorm](https://github.com/csteinmetz1/pyloudnorm) | MIT |
| [python-soundfile](https://github.com/bastibe/python-soundfile) | BSD-3-Clause; its wheels carry libsndfile (LGPL-2.1) |
| [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | BSD-2-Clause; its wheels carry an FFmpeg executable, which may be a GPL build |

FFmpeg is only started as a separate program. If you bundle this tool into an installer or a
Docker image, you redistribute these binaries too, and their licenses apply to you.
