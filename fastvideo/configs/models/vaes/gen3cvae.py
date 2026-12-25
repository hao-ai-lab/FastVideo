# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from fastvideo.configs.models.vaes.cosmosvae import CosmosVAEConfig


@dataclass
class Gen3CVAEConfig(CosmosVAEConfig):
    pass
