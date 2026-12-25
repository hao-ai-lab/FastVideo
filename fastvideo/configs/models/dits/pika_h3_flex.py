# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from fastvideo.configs.models.dits.minimax_h3 import MiniMaxH3Config


@dataclass
class PikaH3FlexDiTConfig(MiniMaxH3Config):
    pass


__all__ = ["PikaH3FlexDiTConfig"]
