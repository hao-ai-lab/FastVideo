# SPDX-License-Identifier: Apache-2.0

import numpy as np

from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)


def test_custom_sigma_list_matches_array() -> None:
    values = [0.9, 0.6, 0.3, 0.1]
    control = FlowUniPCMultistepScheduler(shift=5.0)
    control.set_timesteps(sigmas=np.asarray(values))
    assert control.timesteps.tolist() == [978, 882, 681, 357]

    scheduler = FlowUniPCMultistepScheduler(shift=5.0)
    scheduler.set_timesteps(sigmas=values)
    assert scheduler.timesteps.tolist() == control.timesteps.tolist()
    np.testing.assert_allclose(scheduler.sigmas.numpy(), control.sigmas.numpy())
