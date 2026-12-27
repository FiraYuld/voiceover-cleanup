"""Local, CPU-only voice-over cleanup."""
from pathlib import Path

__version__ = "0.1.0"

VAD_MODEL = Path(__file__).with_name("silero_vad.onnx")
