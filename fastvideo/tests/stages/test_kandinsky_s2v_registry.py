# SPDX-License-Identifier: Apache-2.0
"""Registry routing, preset and pipeline config of the Kandinsky S2V 1.0 distilled checkpoints.

Only the pi-Flow distilled checkpoints are ported, so a name must carry both the
family marker and "distill"; a base checkpoint must not be routed to the
distilled sampler, and no other Kandinsky family may claim an S2V name.
"""
from __future__ import annotations

import PIL.Image
import pytest

from fastvideo import registry
from fastvideo.api.presets import get_preset
from fastvideo.configs.pipelines import KandinskyS2VDistilledConfig, KandinskyS2VDistilledHDConfig, PipelineConfig
from fastvideo.configs.pipelines.kandinsky_s2v import (
    KANDINSKY_S2V_HD_RESOLUTIONS,
    KANDINSKY_S2V_RESOLUTIONS,
)
from fastvideo.pipelines.basic.kandinsky_s2v.stages import select_resolution

LITE_ID = "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers"
PRO_ID = "kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers"
PRESET = "kandinsky_s2v_distilled"


def _claimants(path: str) -> set[str]:
    """Model families of every registry entry whose detector claims ``path``."""
    return {
        registry._CONFIG_REGISTRY[model_id].model_family
        for model_id, detector in registry._MODEL_NAME_DETECTORS if detector(path)
    }


@pytest.mark.parametrize("repo_id", [LITE_ID, PRO_ID])
def test_official_repo_ids_resolve_to_the_distilled_preset(repo_id):
    assert repo_id in registry.get_registered_model_paths()
    assert registry.get_pipeline_config_cls_from_name(repo_id) is KandinskyS2VDistilledConfig
    assert registry.get_preset_selection(repo_id) == (PRESET, "kandinsky_s2v")


@pytest.mark.parametrize("path", [
    "/weights/Kandinsky-S2V-1.0-Lite-distill-Diffusers",
    "/weights/kandinsky_s2v_pro_distill/",
])
def test_local_distilled_dirs_are_claimed_by_s2v_only(path):
    assert _claimants(path) == {"kandinsky_s2v"}


@pytest.mark.parametrize("path", [
    "/weights/Kandinsky-S2V-1.0-Lite-Diffusers",
    "/weights/Kandinsky-S2V-1.0-Pro-Diffusers",
    # "distill" in a parent directory does not make a base checkpoint distilled.
    "/distill/Kandinsky-S2V-1.0-Pro-Diffusers",
])
def test_base_checkpoints_are_not_claimed(path):
    # Neither by the distilled S2V entry nor by Wan-S2V, whose detector also matches "s2v".
    assert _claimants(path) == set()


def test_preset_matches_the_distilled_sampler():
    defaults = get_preset(PRESET, "kandinsky_s2v").defaults
    assert defaults["num_inference_steps"] == 16
    assert defaults["guidance_scale"] == 1.0
    assert defaults["fps"] == 25


def test_vae_decodes_framewise_and_tiles_spatially_only_in_hd():
    sd = PipelineConfig.from_kwargs({"model_path": PRO_ID})
    hd = PipelineConfig.from_kwargs({"model_path": PRO_ID, "pipeline_config": KandinskyS2VDistilledHDConfig()})
    assert isinstance(sd, KandinskyS2VDistilledConfig)
    assert isinstance(hd, KandinskyS2VDistilledHDConfig)
    for config in (sd, hd):
        assert config.vae_config.use_tiling and config.vae_config.use_temporal_tiling
        assert not config.vae_sp
    # SD: the spatial tile exceeds any frame, so only the temporal tiles apply.
    assert sd.vae_config.tile_sample_min_height > max(h for h, _ in KANDINSKY_S2V_HD_RESOLUTIONS)
    assert hd.vae_config.tile_sample_min_height == 256
    assert tuple(sd.allowed_resolutions) == KANDINSKY_S2V_RESOLUTIONS
    assert tuple(hd.allowed_resolutions) == KANDINSKY_S2V_HD_RESOLUTIONS


@pytest.mark.parametrize("vae_tiling,tile", [(True, 256), (False, 1 << 16)])
def test_vae_tiling_kwarg_sets_the_spatial_tile(vae_tiling, tile):
    # As VideoGenerator.from_pretrained: the kwarg lands after __post_init__, the check runs before the VAE is built.
    config = PipelineConfig.from_kwargs({"model_path": LITE_ID, "vae_tiling": vae_tiling})
    config.check_pipeline_config()
    assert config.vae_tiling is vae_tiling
    assert config.vae_config.tile_sample_min_height == config.vae_config.tile_sample_min_width == tile


@pytest.mark.parametrize("size,bucket", [((1280, 704), (512, 768)), ((704, 1280), (768, 512)),
                                         ((600, 600), (512, 512))])
def test_resolution_follows_the_reference_frame(size, bucket):
    assert select_resolution(PIL.Image.new("RGB", size), KANDINSKY_S2V_RESOLUTIONS) == bucket
