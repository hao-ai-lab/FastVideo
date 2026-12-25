# SPDX-License-Identifier: Apache-2.0
from fastvideo.train.models.minimax_h3.minimax_h3 import MiniMaxH3Model
from fastvideo.train.models.minimax_h3.minimax_h3_dmd import (
    MiniMaxH3DMDLatentLayout,
    MiniMaxH3DMDModel,
    MiniMaxH3LoraDMDModel,
)
from fastvideo.train.models.minimax_h3.minimax_h3_pdd import MiniMaxH3PDDModel
from fastvideo.train.models.minimax_h3.minimax_h3_ref2v_dmd import MiniMaxH3Ref2VDMDModel
from fastvideo.train.models.minimax_h3.minimax_h3_ref2v_pdd import MiniMaxH3Ref2VPDDModel

__all__ = [
    "MiniMaxH3DMDLatentLayout",
    "MiniMaxH3DMDModel",
    "MiniMaxH3LoraDMDModel",
    "MiniMaxH3Model",
    "MiniMaxH3PDDModel",
    "MiniMaxH3Ref2VDMDModel",
    "MiniMaxH3Ref2VPDDModel",
]
