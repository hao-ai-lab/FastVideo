# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from fastvideo.train.methods.rl.rewards.frame_rewards import ClipScoreScorer, PickScoreScorer
from fastvideo.train.methods.rl.rewards.media import MultiRewardScorer, RewardScorer, select_first_frame


def build_multi_reward_scorer(
    reward_weights,
    *,
    device="cuda",
    scorers: dict[str, RewardScorer] | None = None,
) -> MultiRewardScorer:
    reg: dict[str, RewardScorer] = dict(scorers) if scorers else {
        "pickscore": PickScoreScorer(device=device),
        "clipscore": ClipScoreScorer(device=device),
    }
    return MultiRewardScorer(reward_weights, scorers=reg)


__all__ = ["ClipScoreScorer", "MultiRewardScorer", "PickScoreScorer", "RewardScorer", "build_multi_reward_scorer", "select_first_frame"]
