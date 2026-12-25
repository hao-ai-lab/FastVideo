# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

DENSE_FP4_PREFIX_API = (
    "scale_and_quant_fp4",
    "scale_and_quant_fp4_permute",
    "scale_and_quant_fp4_transpose",
    "blockscaled_fp4_attn",
    "_zero_delta_s",
)


def has_dense_fp4_prefix_api(api) -> bool:
    return all(hasattr(api, name) for name in DENSE_FP4_PREFIX_API)


def dense_fp4_prefix_attention(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    k_prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
    v_prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
    q_prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
    kv_len: int | None = None,
    single_level_p_quant: bool = True,
) -> torch.Tensor | None:
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or q.shape[-1] != 128
        or (v is not None and (v.dtype != q.dtype or v.shape[-1] != 128))
        or torch.cuda.get_device_capability(q.device)[0] != 12
    ):
        return None

    from fastvideo.attention.backends.attn_qat_infer import _get_attn_qat_infer

    kernel = _get_attn_qat_infer()
    if kernel is None:
        return None

    k_len = k_prequant[0].shape[2] if k_prequant is not None else (-1 if k is None else k.shape[2])
    v_len = v_prequant[0].shape[3] * 2 if v_prequant is not None else (-1 if v is None else v.shape[2])
    if q.shape[2] % 128 == 0 and k_len % 128 == 0 and v_len == k_len:
        try:
            import attn_qat_infer.api as api
        except ImportError:
            api = None
        if api is not None and has_dense_fp4_prefix_api(api):
            valid_kv = k_len if kv_len is None else kv_len
            if q_prequant is not None and q_prequant[0].shape[2] == q.shape[2] and q_prequant[0].shape[-1] == q.shape[-1] // 2:
                q_pack = q_prequant
            else:
                q_pack = api.scale_and_quant_fp4(q)
            k_pack = k_prequant if k_prequant is not None else api.scale_and_quant_fp4_permute(k)
            v_pack = v_prequant if v_prequant is not None else api.scale_and_quant_fp4_transpose(v)
            delta_s = api._zero_delta_s(q.shape[0], q.shape[1], k_len, q.device)
            out = api.blockscaled_fp4_attn(
                q_pack, k_pack, v_pack, delta_s, valid_kv, False, False, q.dtype == torch.bfloat16, single_level_p_quant
            )[0]
            return out[:, :, : q.shape[2], :].contiguous()

    if k is None or v is None:
        return None
    if kv_len is not None:
        k, v = k[:, :, :kv_len], v[:, :, :kv_len]
    return kernel(q, k, v, is_causal=False, per_block_mean=False, single_level_p_quant=single_level_p_quant)
