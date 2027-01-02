# SPDX-License-Identifier: Apache-2.0
"""Self-forcing distillation losses and gradients, at SP=1 and SP=2.

The real generator and critic losses run on tiny randomly initialized models
with activation checkpointing, as the shipped recipes do. Every rank must match
a single-process run without checkpointing in which each grad-enabled generator
call gets its own copy of the KV cache. That run is a reference for the
gradients, not a mode the Wan pipeline supports. This covers two contracts:

* The DiTs handle sequence parallelism themselves, so the pipelines give every
  rank the full latents and keep an SP group on one random stream.
* Backward recomputes the rollout from its caches, so the generator call must
  not depend on cache state that changes before backward.

The workers pin the CPU platform so the check runs on gloo without GPUs, even
on a host that exposes them.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn

SP_WORLD_SIZE = 2
SEED = 2153
# The shortest rollout the pipelines support, and the shipped default.
NUM_LATENT_FRAMES = 21
LATENT_CHANNELS = 16
LATENT_SIZE = 4
TEXT_LEN = 8
TEXT_DIM = 16
IMAGE_DIM = 8
VAE_TIME_COMPRESSION_RATIO = 4
TORCHRUN_TIMEOUT_SECONDS = 600


def _pin_cpu_platform() -> None:
    # Platform selection is lazy; pin it before the pipeline modules resolve it
    # and before they import get_local_torch_device by name.
    import fastvideo.distributed as fv_distributed
    import fastvideo.platforms as platforms
    from fastvideo.distributed import parallel_state
    from fastvideo.distributed.device_communicators.cpu_communicator import CpuCommunicator
    from fastvideo.platforms.cpu import CpuPlatform

    platforms._current_platform = CpuPlatform()
    parallel_state.get_local_torch_device = lambda: torch.device("cpu")
    fv_distributed.get_local_torch_device = parallel_state.get_local_torch_device
    # CpuCommunicator.all_gather has no backward, and gloo rejects the
    # reduce-scatter behind the one CUDA uses. This one has the same gradient.
    CpuCommunicator.all_gather = lambda self, input_, dim=-1: torch.cat(
        dist_nn.all_gather(input_, group=self.device_group), dim=dim)


def _cast_inputs_to_fp32(_module, args, kwargs):
    # Stands in for the CUDA autocast region of the training loop: the pipelines
    # hand bf16 conditioning to FP32 models.
    def cast(value):
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return value.float()
        if isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
            return [cast(item) for item in value]
        return value

    return tuple(cast(arg) for arg in args), {name: cast(value) for name, value in kwargs.items()}


def _isolate_kv_cache(_module, args, kwargs):
    # With a private cache per grad-enabled call, the rest of the rollout cannot
    # overwrite a tensor that autograd saved, so no recompute is needed.
    if torch.is_grad_enabled() and kwargs.get("kv_cache") is not None:
        kv_cache = [{name: value.clone() for name, value in block.items()} for block in kwargs["kv_cache"]]
        kwargs = {**kwargs, "kv_cache": kv_cache}
    return args, kwargs


def _build_model(model_cls, config, seed: int) -> torch.nn.Module:
    model = model_cls(config=config, hf_config={}).to(dtype=torch.float32)
    # ReplicatedLinear weights are allocated with torch.empty and frozen.
    model.requires_grad_(True)
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim > 1:
                torch.nn.init.xavier_uniform_(param)
            elif name.endswith("weight") and "norm" in name:
                param.fill_(1.0)
            else:
                param.normal_(std=0.02)
    model.register_forward_pre_hook(_cast_inputs_to_fp32, with_kwargs=True)
    return model


def _tiny_arch_kwargs() -> dict[str, object]:
    return {
        "num_attention_heads": 4,
        "attention_head_dim": 8,
        "out_channels": LATENT_CHANNELS,
        "freq_dim": 16,
        "ffn_dim": 64,
        "num_layers": 2,
        "patch_size": (1, 2, 2),
    }


def _wan_classes():
    from fastvideo.models.wan.causal_transformer import CausalWanTransformer3DModel
    from fastvideo.models.wan.config import WanVideoArchConfig, WanVideoConfig
    from fastvideo.models.wan.transformer import WanTransformer3DModel
    from fastvideo.training.wan_self_forcing_distillation_pipeline import WanSelfForcingDistillationPipeline

    arch_config = WanVideoArchConfig(in_channels=LATENT_CHANNELS, text_dim=TEXT_DIM, **_tiny_arch_kwargs())
    config = WanVideoConfig(arch_config=arch_config)
    return WanSelfForcingDistillationPipeline, CausalWanTransformer3DModel, WanTransformer3DModel, config


def _matrixgame2_classes():
    from fastvideo.configs.models.dits.matrixgame2 import MatrixGame2WanVideoArchConfig, MatrixGame2WanVideoConfig
    from fastvideo.models.dits.matrixgame2.causal_model import CausalMatrixGame2WanModel
    from fastvideo.models.dits.matrixgame2.model import MatrixGame2WanModel
    from fastvideo.training.matrixgame2_self_forcing_distillation_pipeline import (
        MatrixGame2SelfForcingDistillationPipeline)

    arch_config = MatrixGame2WanVideoArchConfig(
        # Noise plus cond_concat, which is a 4-channel mask and the image latents.
        in_channels=2 * LATENT_CHANNELS + VAE_TIME_COMPRESSION_RATIO,
        text_dim=0,
        image_dim=IMAGE_DIM,
        local_attn_size=6,
        action_config={
            "blocks": [0, 1],
            "enable_mouse": True,
            "enable_keyboard": True,
            "heads_num": 2,
            "hidden_size": 8,
            "img_hidden_size": 32,
            "keyboard_dim_in": 4,
            # ActionModule builds its RoPE table for a fixed 64-dim head.
            "keyboard_hidden_dim": 128,
            "mouse_dim_in": 2,
            "mouse_hidden_dim": 128,
            "mouse_qk_dim_list": [8, 28, 28],
            "patch_size": [1, 2, 2],
            "qk_norm": True,
            "qkv_bias": False,
            "rope_dim_list": [8, 28, 28],
            "rope_theta": 256,
            "vae_time_compression_ratio": VAE_TIME_COMPRESSION_RATIO,
            "windows_size": 3,
        },
        **_tiny_arch_kwargs(),
    )
    config = MatrixGame2WanVideoConfig(arch_config=arch_config)
    return MatrixGame2SelfForcingDistillationPipeline, CausalMatrixGame2WanModel, MatrixGame2WanModel, config


MODEL_CLASSES = {"wan": _wan_classes, "matrixgame2": _matrixgame2_classes}
# The shipped recipes set same_step_across_blocks; the argument defaults to False.
CASES = [(model_name, same_step) for model_name in sorted(MODEL_CLASSES) for same_step in (True, False)]


def _build_pipeline(model_name: str, same_step: bool, sp_size: int, checkpointing: bool):
    from fastvideo.models.schedulers.scheduling_self_forcing_flow_match import SelfForcingFlowMatchScheduler
    from fastvideo.training.activation_checkpoint import apply_activation_checkpointing

    pipeline_cls, generator_cls, score_cls, config = MODEL_CLASSES[model_name]()
    generator = _build_model(generator_cls, config, SEED + 1)
    real_score = _build_model(score_cls, config, SEED + 2).requires_grad_(False)
    fake_score = _build_model(score_cls, config, SEED + 3)
    if checkpointing:
        generator = apply_activation_checkpointing(generator, checkpointing_type="full")
        fake_score = apply_activation_checkpointing(fake_score, checkpointing_type="full")
    else:
        generator.register_forward_pre_hook(_isolate_kv_cache, with_kwargs=True)

    pipeline = pipeline_cls.__new__(pipeline_cls)
    vae_arch_config = SimpleNamespace(temporal_compression_ratio=VAE_TIME_COMPRESSION_RATIO)
    state = {
        "training_args":
        SimpleNamespace(
            sp_size=sp_size,
            num_latent_t=NUM_LATENT_FRAMES,
            simulate_generator_forward=True,
            weighting_scheme="uniform",
            logit_mean=0.0,
            logit_std=1.0,
            mode_scale=1.29,
            boundary_ratio=None,
            pipeline_config=SimpleNamespace(vae_config=SimpleNamespace(arch_config=vae_arch_config)),
        ),
        "device": torch.device("cpu"),
        "tracker": SimpleNamespace(timed=lambda _name: nullcontext()),
        "global_rank": dist.get_rank(),
        "sp_world_size": sp_size,
        "rank_in_sp_group": dist.get_rank(),
        "transformer": generator,
        "transformer_2": None,
        "real_score_transformer": real_score,
        "real_score_transformer_2": None,
        "fake_score_transformer": fake_score,
        "fake_score_transformer_2": None,
        "boundary_timestep": None,
        "real_score_guidance_scale": 3.0,
        "noise_scheduler": SelfForcingFlowMatchScheduler(num_inference_steps=1000,
                                                         shift=5.0,
                                                         sigma_min=0.0,
                                                         extra_one_step=True,
                                                         training=True),
        "noise_random_generator": torch.Generator().manual_seed(SEED),
        "noise_gen_cuda": torch.Generator().manual_seed(SEED),
        "denoising_step_list": torch.tensor([1000, 750, 500, 250]),
        "num_train_timestep": 1000,
        "min_timestep": 20,
        "max_timestep": 980,
        "timestep_shift": 5.0,
        "num_frame_per_block": 3,
        "independent_first_frame": False,
        "same_step_across_blocks": same_step,
        "last_step_only": False,
        "context_noise": 0,
    }
    for name, value in state.items():
        setattr(pipeline, name, value)
    return pipeline


def _build_batch(model_name: str, pipeline):
    from fastvideo.pipelines.pipeline_batch_info import TrainingBatch

    generator = torch.Generator().manual_seed(SEED + 4)
    batch = TrainingBatch()
    latent_shape = (1, LATENT_CHANNELS, NUM_LATENT_FRAMES, LATENT_SIZE, LATENT_SIZE)
    batch.latents = torch.randn(latent_shape, generator=generator)
    if model_name == "wan":
        batch.encoder_hidden_states = torch.randn(1, TEXT_LEN, TEXT_DIM, generator=generator)
        batch.encoder_attention_mask = torch.ones(1, TEXT_LEN)
        pipeline.negative_prompt_embeds = torch.randn(1, TEXT_LEN, TEXT_DIM, generator=generator)
        pipeline.negative_prompt_attention_mask = torch.ones(1, TEXT_LEN)
    else:
        num_action_frames = (NUM_LATENT_FRAMES - 1) * VAE_TIME_COMPRESSION_RATIO + 1
        batch.image_embeds = torch.randn(1, 257, IMAGE_DIM, generator=generator)
        batch.image_latents = torch.randn(latent_shape, generator=generator)
        batch.keyboard_cond = torch.randn(1, num_action_frames, 4, generator=generator)
        batch.mouse_cond = torch.randn(1, num_action_frames, 2, generator=generator)
    return pipeline._prepare_dit_inputs(batch)


def _collect_grads(prefix: str, model: torch.nn.Module, sp_size: int) -> dict[str, torch.Tensor]:
    grads = {}
    for name, param in model.named_parameters():
        grad = param.grad if param.grad is not None else torch.zeros_like(param)
        if sp_size > 1:
            # FSDP averages gradients over the ranks of an SP group.
            dist.all_reduce(grad, op=dist.ReduceOp.AVG)
        grads[f"{prefix}.{name.replace('_checkpoint_wrapped_module.', '')}"] = grad
    return grads


def _run_case(model_name: str, same_step: bool, sp_size: int, checkpointing: bool) -> dict[str, torch.Tensor]:
    from fastvideo.forward_context import set_forward_context

    pipeline = _build_pipeline(model_name, same_step, sp_size, checkpointing)
    batch = _build_batch(model_name, pipeline)

    # The training loop seeds every rank of an SP group identically.
    torch.manual_seed(SEED)
    generator_loss, _ = pipeline.generator_loss(batch)
    with set_forward_context(current_timestep=batch.timesteps, attn_metadata=None):
        generator_loss.backward()
    results = {
        "generator_loss": generator_loss.detach(),
        "generator_pred_video": batch.dmd_latent_vis_dict["generator_pred_video"],
        "dmd_timestep": batch.dmd_latent_vis_dict["dmd_timestep"].float(),
    }

    critic_loss, _ = pipeline.critic_loss(batch)
    with set_forward_context(current_timestep=batch.timesteps, attn_metadata=None):
        critic_loss.backward()
    return {
        **results,
        "critic_loss": critic_loss.detach(),
        "critic_timestep": batch.fake_score_latent_vis_dict["fake_score_timestep"].float(),
        **_collect_grads("generator", pipeline.transformer, sp_size),
        **_collect_grads("critic", pipeline.fake_score_transformer, sp_size),
    }


def _run_worker(sp_size: int, output_dir: Path) -> None:
    _pin_cpu_platform()
    from fastvideo.distributed import (
        cleanup_dist_env_and_memory,
        maybe_init_distributed_environment_and_model_parallel,
    )

    try:
        maybe_init_distributed_environment_and_model_parallel(1, sp_size)
        if sp_size == 1:
            reference = {case: _run_case(*case, sp_size, checkpointing=False) for case in CASES}
            torch.save(reference, output_dir / "reference.pt")
        results = {case: _run_case(*case, sp_size, checkpointing=True) for case in CASES}
        torch.save(results, output_dir / f"sp{sp_size}_rank{dist.get_rank()}.pt")
        dist.barrier()
    finally:
        cleanup_dist_env_and_memory()


def _run_torchrun(sp_size: int, output_dir: Path) -> None:
    from fastvideo import envs

    # --standalone binds the rendezvous port atomically, avoiding the
    # free-port-probe race a hand-picked --master_port would have.
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(sp_size),
        str(Path(__file__).resolve()),
        "--sp-worker",
        "--sp-size",
        str(sp_size),
        "--output-dir",
        str(output_dir),
    ]
    # The torchrun workers inherit the override from this process.
    with envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"):
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=TORCHRUN_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        timed_out = True
        # torchrun starts each worker in its own session, so killing the launcher
        # or its process group leaves them running. On SIGTERM it stops them.
        process.terminate()
        stdout, stderr = process.communicate()
    if timed_out or process.returncode != 0:
        reason = f"timed out after {TORCHRUN_TIMEOUT_SECONDS}s" if timed_out else f"failed with code {process.returncode}"
        raise RuntimeError(f"sp_size={sp_size} worker {reason}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}")


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[tuple[str, bool], dict[str, torch.Tensor]]]:
    output_dir = tmp_path_factory.mktemp("sp_self_forcing")
    for sp_size in (1, SP_WORLD_SIZE):
        _run_torchrun(sp_size, output_dir)
    return {path.stem: torch.load(path) for path in output_dir.glob("*.pt")}


@pytest.mark.parametrize(("model_name", "same_step"), CASES)
def test_self_forcing_step_matches_plain_autograd(model_name: str, same_step: bool, results) -> None:
    case = (model_name, same_step)
    reference = results["reference"][case]
    for name, tensor in reference.items():
        assert torch.isfinite(tensor).all(), f"reference {name} has non-finite values"
        assert tensor.abs().max() > 0, f"reference {name} is all zero"

    failures = []
    for run in ("sp1_rank0", *(f"sp{SP_WORLD_SIZE}_rank{rank}" for rank in range(SP_WORLD_SIZE))):
        for name, expected in reference.items():
            actual = results[run][case][name]
            if actual.shape != expected.shape:
                failures.append(f"{run}: {name} shape {tuple(actual.shape)} != {tuple(expected.shape)}")
            elif not torch.allclose(actual, expected, rtol=1e-4, atol=1e-6):
                failures.append(f"{run}: {name} max abs diff {(actual - expected).abs().max().item():.3e}")
    assert not failures, f"{len(failures)} tensors differ from the reference:\n" + "\n".join(failures[:20])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sp-worker", action="store_true")
    parser.add_argument("--sp-size", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.sp_worker:
        raise SystemExit("This module is intended to be run by pytest.")
    _run_worker(args.sp_size, args.output_dir)
