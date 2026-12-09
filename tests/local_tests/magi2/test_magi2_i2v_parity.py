# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Preview image-to-video conditioning against the official code.

The release conditions on the image as clean reference tokens after the text
(``[special token | image tokens]``), not by replacing the first latent. Each
boundary is compared with the official implementation:

* the ``<Figure 1>`` prompt hint and the special-token pooling
  (``Magi2InferenceEngine._ensure_figure_tokens``,
  ``Qwen35TextEncoder.get_special_token``): exact;
* image loading, letterboxing, resizing and normalization
  (``Magi2InferenceEngine._encode_images`` up to the VAE): exact;
* the Wan2.2 VAE latent of the image (official ``Wan2_2_VAE`` from the
  release ``.pth`` vs the FastVideo stage on the converted Diffusers VAE);
* the packed CFG step with the image block (``Magi2PreviewSampler`` +
  ``Magi2DataProxy``), with and without ``use_ref_for_uncond``: exact;
* a reduced DiT forward on official i2v packed inputs: bit-identical.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import torch

from fastvideo.pipelines.basic.magi2.packing import Magi2RefImage, Magi2Sample, pack, unpack
from fastvideo.pipelines.basic.magi2.prompt import isolate_cjk_characters, normalize_prompt
from fastvideo.pipelines.basic.magi2.reference_image import (FIGURE_TOKEN, add_figure_reference, figure_token_indices,
                                                             pool_special_token, preprocess_reference_image)
from tests.local_tests.magi2._common import diff_stats, dist_single_rank, require_cuda
from tests.local_tests.magi2.test_magi2_preview_tiny_parity import (_build_pair, deterministic_algorithms, exact_mode,
                                                                    official)
from tests.local_tests.magi2.test_magi2_real_weights_parity import FASTVIDEO_DIR, RELEASE_DIR, _require

__all__ = ["deterministic_algorithms", "dist_single_rank", "exact_mode", "official"]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _official_dir() -> Path:
    from tests.local_tests.helpers.magi2_official import official_dir
    return official_dir()


def _import_engine():
    """``inference.pipeline.inference_engine``; its Turbo VAE import needs ``magi_compiler.api``."""
    from tests.local_tests.helpers.magi2_official import import_official
    api = types.ModuleType("magi_compiler.api")
    api.magi_compile = lambda *args, **kwargs: (args[0] if len(args) == 1 and callable(args[0]) and not kwargs else
                                                (lambda obj: obj))
    preexisting = "magi_compiler.api" in sys.modules
    sys.modules.setdefault("magi_compiler.api", api)
    try:
        return import_official("inference.pipeline.inference_engine")
    finally:
        if not preexisting:
            sys.modules.pop("magi_compiler.api", None)


def _sample(name: str) -> Path:
    path = _official_dir() / "assets" / name
    if not path.exists():
        pytest.skip(f"{path} not found")
    return path


def _prompts() -> list[str]:
    return [
        _sample("sample_000.txt").read_text(),
        (_REPO_ROOT / "assets" / "prompts" / "magi2_preview_t2v.json").read_text(),
        json.dumps({"caption": "no global layer"}),
        "一只橘猫在钢琴上走过，琴键发出声音。",
        "[1, 2]",
        "42",
    ]


def test_figure_prompt_hint_matches_official():
    engine = _import_engine()
    qwen = sys.modules["inference.model.qwen35"]
    encoder = qwen.Qwen35TextEncoder.__new__(qwen.Qwen35TextEncoder)
    for prompt in _prompts():
        ours = add_figure_reference(prompt)
        ref = engine.Magi2InferenceEngine._ensure_figure_tokens(prompt, [1])
        assert ours == ref
        assert normalize_prompt(ours) == encoder._normalize_prompt(ref)
        assert FIGURE_TOKEN in normalize_prompt(ours)


def test_figure_special_token_matches_official(monkeypatch):
    _require(RELEASE_DIR / "text_encoder" / "tokenizer.json")
    _require(FASTVIDEO_DIR / "tokenizer")
    _import_engine()
    qwen = sys.modules["inference.model.qwen35"]
    import transformers
    from transformers import AutoTokenizer

    # Only the tokenizer half of the official encoder is needed.
    class _NoModel:

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return torch.nn.Linear(1, 1)

    monkeypatch.setattr(transformers, "Qwen3_5TextModel", _NoModel)
    official = qwen.Qwen35TextEncoder(str(RELEASE_DIR / "text_encoder"), device="cpu")
    tokenizer = isolate_cjk_characters(AutoTokenizer.from_pretrained(str(FASTVIDEO_DIR / "tokenizer")))

    gen = torch.Generator().manual_seed(0)
    for prompt in _prompts():
        prompt = add_figure_reference(prompt)
        normalized = normalize_prompt(prompt)
        n_tokens = len(tokenizer(normalized)["input_ids"])
        feats = torch.randn(1, n_tokens, 64, generator=gen).bfloat16()
        indices = figure_token_indices(tokenizer, normalized, FIGURE_TOKEN, 7000)
        assert indices == official.get_target_token_indices(prompt, FIGURE_TOKEN)
        assert indices, "the hint must be found"
        ours = pool_special_token(feats, indices)
        ref = official.get_special_token(prompt, [FIGURE_TOKEN], feats)
        assert torch.equal(ours.unsqueeze(0), ref)


def _official_engine_capturing_pixels(engine_mod, ref_image_type: str):
    """An official engine whose VAE records the pixels it is asked to encode."""
    from diffusers.video_processor import VideoProcessor
    offload = sys.modules["inference.common.offload_utils"]
    captured: list[torch.Tensor] = []

    class _CapturingVAE:

        def encode(self, x):
            captured.append(x.clone())
            return torch.zeros(1, 48, 1, x.shape[-2] // 16, x.shape[-1] // 16)

    eng = engine_mod.Magi2InferenceEngine.__new__(engine_mod.Magi2InferenceEngine)
    eng.vae = _CapturingVAE()
    eng._vae_mode = offload.OffloadMode.GPU
    eng.device = "cpu"
    eng.dtype = torch.bfloat16
    eng.ref_image_type = ref_image_type
    eng.image_broadcaster = types.SimpleNamespace(is_src_rank=True, broadcast=lambda t: t)
    # configs/magi2_preview.json: vae_stride [4, 16, 16].
    eng.video_processor = VideoProcessor(vae_scale_factor=2 * 16)
    return eng, captured


def _test_images(tmp_path: Path) -> list[Path]:
    import PIL.Image
    gen = torch.Generator().manual_seed(1)
    paths = [_sample("sample_000.jpeg"), _sample("sample_001.jpeg")]
    for name, (w, h) in {"portrait.png": (301, 707), "small.png": (90, 50), "square.png": (512, 512)}.items():
        pixels = torch.randint(0, 256, (h, w, 3), generator=gen, dtype=torch.uint8).numpy()
        PIL.Image.fromarray(pixels).save(tmp_path / name)
        paths.append(tmp_path / name)
    return paths


@pytest.mark.parametrize("ref_image_type", ["original", "square"])
def test_reference_image_preprocessing_matches_official(tmp_path, ref_image_type):
    from fastvideo.models.vision_utils import load_image
    engine_mod = _import_engine()
    for path in _test_images(tmp_path):
        eng, captured = _official_engine_capturing_pixels(engine_mod, ref_image_type)
        feat, feat_len, ids = eng._encode_images(str(path), 512, 896)
        ours = preprocess_reference_image(load_image(str(path)), 512, 896, ref_image_type=ref_image_type)
        assert ours.dtype == captured[0].dtype == torch.float32
        assert torch.equal(ours, captured[0]), path.name
        assert feat.shape[:4] == (1, 1, 48, 1)
        assert feat_len.tolist() == [[[ours.shape[-2] // 16, ours.shape[-1] // 16]]]
        assert ids.tolist() == [[1]]


@torch.no_grad()
def test_reference_image_latent_matches_official(dist_single_rank, monkeypatch):
    """Eager on both sides: the official Wan2.2 VAE decorates its layers with
    ``torch.compile`` (which fails under torch 2.12 dynamo here), so both run
    the same fp32 kernels uncompiled."""
    import torch._dynamo
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    require_cuda()
    _require(RELEASE_DIR / "vae" / "Wan2.2_VAE.pth")
    _require(FASTVIDEO_DIR / "vae")
    from fastvideo.configs.pipelines.magi2 import Magi2T2VConfig
    from fastvideo.fastvideo_args import FastVideoArgs
    from fastvideo.models.loader.component_loader import VAELoader
    from fastvideo.models.vision_utils import load_image
    from fastvideo.pipelines.basic.magi2.stages import Magi2ReferenceImageStage
    from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
    from tests.local_tests.helpers.magi2_official import import_official

    image_path = str(_sample("sample_000.jpeg"))
    pixels = preprocess_reference_image(load_image(image_path), 512, 896).cuda()

    vae2_2 = import_official("inference.model.vae2_2")
    official_vae = vae2_2.get_vae2_2(str(RELEASE_DIR / "vae" / "Wan2.2_VAE.pth"), "cuda", torch.float32)
    ref = official_vae.encode(pixels)
    del official_vae
    torch.cuda.empty_cache()

    pipeline_config = Magi2T2VConfig()
    args = FastVideoArgs(model_path=str(FASTVIDEO_DIR), pipeline_config=pipeline_config)
    args.vae_cpu_offload = False
    vae = VAELoader().load(str(FASTVIDEO_DIR / "vae"), args)
    batch = ForwardBatch(data_type="video",
                         prompt="A girl walks out of a forest.",
                         pil_image=load_image(image_path),
                         height=512,
                         width=896)
    batch = Magi2ReferenceImageStage(vae=vae).forward(batch, args)
    ours = batch.image_latent
    print(f"[magi2 i2v latent] shape={tuple(ours.shape)} {diff_stats(ours, ref)}")
    assert ours.shape == ref.shape == (1, 48, 1, 30, 56)
    assert batch.prompt == add_figure_reference("A girl walks out of a forest.")
    assert torch.equal(ours, ref)


def _official_i2v_model_input(sampler_mod, proxy_mod, *, latent, audio, txt, null_txt, image, special, keep_ref,
                              device):
    sampler = sampler_mod.Magi2PreviewSampler(model=None, data_proxy=None, device=device, dtype=torch.bfloat16)
    h, w = image.shape[-2:]
    return sampler.prepare_model_input(latent=latent,
                                       audio_latent=audio,
                                       txt_feat=txt,
                                       null_txt_feat=null_txt,
                                       ref_audio_feat=torch.zeros(1, 0, 64, device=device),
                                       ref_image_feat=image.reshape(1, 1, 48, 1, h, w),
                                       ref_image_feat_len=torch.tensor([[[h, w]]], dtype=torch.long),
                                       ref_image_special_token_embedding=special.reshape(1, 1, -1),
                                       t=torch.tensor(612.5, device=device),
                                       cfg_config=proxy_mod.CFGConfig(use_ref_for_uncond=keep_ref))


@pytest.mark.parametrize("keep_ref", [True, False])
@torch.no_grad()
def test_i2v_pack_matches_official_data_proxy(keep_ref):
    from tests.local_tests.helpers.magi2_official import import_official
    proxy_mod = import_official("inference.pipeline.preview_data_proxy")
    cfg_mod = import_official("inference.common.magi2_config")
    sampler_mod = import_official("inference.pipeline.sampler")

    gen = torch.Generator().manual_seed(0)
    latent = torch.randn(1, 48, 5, 6, 10, generator=gen)
    audio = torch.randn(1, 37, 64, generator=gen)
    txt = torch.randn(1, 23, 5120, generator=gen).bfloat16()
    null_txt = torch.randn(1, 17, 5120, generator=gen).bfloat16()
    image = torch.randn(48, 1, 4, 7, generator=gen)
    special = torch.randn(5120, generator=gen).bfloat16()

    model_input = _official_i2v_model_input(sampler_mod,
                                            proxy_mod,
                                            latent=latent,
                                            audio=audio,
                                            txt=txt,
                                            null_txt=null_txt,
                                            image=image,
                                            special=special,
                                            keep_ref=keep_ref,
                                            device="cpu")
    proxy = proxy_mod.Magi2DataProxy(cfg_mod.DataProxyConfig())
    ref_x, ref_coords, ref_modality, ref_varlen, ref_time = proxy.process_input(model_input)

    t_norm = torch.tensor(612.5) / 1000.0
    uncond_image = image if keep_ref else torch.zeros_like(image)
    packed = pack([
        Magi2Sample(video=latent[0],
                    audio=audio[0],
                    text=txt[0],
                    t=t_norm,
                    ref_images=[Magi2RefImage(latent=image, special_token=special)]),
        Magi2Sample(video=latent[0],
                    audio=audio[0],
                    text=null_txt[0],
                    t=t_norm,
                    ref_images=[Magi2RefImage(latent=uncond_image, special_token=special)]),
    ])
    assert torch.equal(packed.tokens, ref_x)
    assert torch.equal(packed.coords, ref_coords)
    assert torch.equal(packed.modality, ref_modality)
    assert torch.equal(packed.time_tokens, ref_time)
    assert packed.seqlens == ref_varlen.cu_seqlens_q.diff().tolist()

    fake_out = torch.randn(ref_x.shape[0], 64, generator=gen)
    ref_video, ref_audio = proxy.process_output(fake_out)
    videos, audios = unpack(packed, fake_out)
    assert torch.equal(torch.stack(videos), ref_video)
    assert torch.equal(torch.stack(audios), ref_audio)


@torch.no_grad()
def test_magi2_preview_tiny_i2v_forward_bitwise(dist_single_rank, official, exact_mode):
    """The reduced DiT on the official i2v packed inputs (image tokens routed as
    video, special token as text, image RoPE past the clip)."""
    require_cuda()
    ref, ours = _build_pair(official, moe_backend="triton", deterministic=True)
    for module in ref.modules():
        if type(module).__name__ == "MultiModalityRMSNorm":
            module.backend = "torch"
    gen = torch.Generator(device="cuda").manual_seed(3)
    model_input = _official_i2v_model_input(official["sampler"],
                                            official["proxy"],
                                            latent=torch.randn(1, 48, 3, 4, 6, device="cuda", generator=gen),
                                            audio=torch.randn(1, 10, 64, device="cuda", generator=gen),
                                            txt=torch.randn(1, 12, 256, device="cuda", generator=gen).bfloat16(),
                                            null_txt=torch.randn(1, 9, 256, device="cuda", generator=gen).bfloat16(),
                                            image=torch.randn(48, 1, 3, 5, device="cuda", generator=gen),
                                            special=torch.randn(256, device="cuda", generator=gen).bfloat16(),
                                            keep_ref=True,
                                            device="cuda")
    proxy = official["proxy"].Magi2DataProxy(official["config"].DataProxyConfig())
    x, coords, modality, varlen, time_tokens = proxy.process_input(model_input)
    ref_out = ref(x, coords, modality, varlen, time_tokens)
    our_out = ours(x,
                   coords_mapping=coords,
                   modality_mapping=modality,
                   seqlens=varlen.cu_seqlens_q.diff().tolist(),
                   time_token_sequence=time_tokens)
    print(f"[magi2 tiny i2v bitwise] {diff_stats(our_out, ref_out)}")
    assert torch.equal(our_out, ref_out)
