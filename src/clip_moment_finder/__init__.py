"""clip-moment-finder: find the best moments for short clips in a long video."""
from .audio import peaks_from_audio
from .finder import Moment, MomentFinder

__all__ = ["MomentFinder", "Moment", "peaks_from_audio"]
__version__ = "0.1.0"
