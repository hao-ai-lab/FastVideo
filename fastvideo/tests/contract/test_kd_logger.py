# SPDX-License-Identifier: Apache-2.0

from fastvideo.logger import init_logger
from fastvideo.train.methods.knowledge_distillation import kd


def test_kd_uses_fastvideo_logger():
    assert kd.init_logger is init_logger
    assert kd.logger.name == kd.__name__
    assert callable(kd.logger.info_once)
