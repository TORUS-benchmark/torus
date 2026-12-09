"""TORUS Audio-Omni adapter package (the reference adapter). run.py imports this package and takes
the one ModelAdapter subclass it exposes."""
from .adapter import AudioOmniAdapter

__all__ = ["AudioOmniAdapter"]
