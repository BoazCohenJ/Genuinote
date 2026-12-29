"""Genuinote: find AI-generated songs in your own music library, locally."""
__version__ = "0.1.1"

from .detector import Detector  # noqa: E402

__all__ = ["Detector", "__version__"]
