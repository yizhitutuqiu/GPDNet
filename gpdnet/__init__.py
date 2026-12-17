"""GPDNet: bidirectional joint-muscle prediction."""

from .prior import Prior
from .model import GPDNet

__all__ = ["GPDNet", "Prior"]
