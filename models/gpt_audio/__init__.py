"""TORUS gpt-audio adapter package (listen-only). run.py imports this package and takes the one
ModelAdapter subclass it exposes."""
from .adapter import GptAudioAdapter

__all__ = ["GptAudioAdapter"]
