"""TORUS Audex adapter package (Audex-30B and Audex-2B). run.py imports this package and takes the
one ModelAdapter subclass it exposes."""
from .adapter import AudexAdapter

__all__ = ["AudexAdapter"]
