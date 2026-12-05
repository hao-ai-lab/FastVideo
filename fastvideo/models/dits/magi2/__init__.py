# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Preview DiT and 1080p refiner DiT (SandAI-org/MAGI-2-preview)."""

from fastvideo.models.dits.magi2.model import EntryClass, Magi2PreviewTransformer
from fastvideo.models.dits.magi2.refiner import Magi2RefinerTransformer

__all__ = ["EntryClass", "Magi2PreviewTransformer", "Magi2RefinerTransformer"]
