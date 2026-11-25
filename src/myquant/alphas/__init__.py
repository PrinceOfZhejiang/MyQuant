"""Alpha strategy library."""

from myquant.alphas.examples import (
    MultiMATrendAlpha,
    OpenCloseMeanRevAlpha,
    VolumeCLVReversalAlpha,
)

__all__ = [
    "VolumeCLVReversalAlpha",
    "OpenCloseMeanRevAlpha",
    "MultiMATrendAlpha",
]
