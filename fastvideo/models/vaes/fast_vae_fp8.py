# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
from torch import nn

FP8_MAX = 448.0
FP8_DTYPE = torch.float8_e4m3fn


def _quantize_e4m3(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = tensor.abs().amax().float().clamp(min=1e-12) / FP8_MAX
    q = (tensor / scale.to(tensor.dtype)).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return q, scale.view(1)


class FP8Linear(nn.Module):
    def __init__(self, linear: nn.Linear, *, static_activation: bool = False) -> None:
        super().__init__()
        out_features, in_features = linear.weight.shape
        w_q, w_scale = _quantize_e4m3(linear.weight.detach())
        bias = None if linear.bias is None else linear.bias.detach().clone()
        unit = torch.ones(1, dtype=torch.float32, device=linear.weight.device)

        self.register_buffer("weight_fp8", w_q, persistent=False)
        self.register_buffer("weight_scale", w_scale, persistent=False)
        self.register_buffer("bias", bias, persistent=False)
        self.register_buffer("unit_scale", unit, persistent=False)

        self.static_activation = bool(static_activation)
        self.in_features = int(in_features)
        self.out_features = int(out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        if self.static_activation:
            x_q = x2d.clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
            a_scale = self.unit_scale
        else:
            x_q, a_scale = _quantize_e4m3(x2d)

        res = torch._scaled_mm(
            x_q,
            self.weight_fp8.t(),
            scale_a=a_scale,
            scale_b=self.weight_scale,
            out_dtype=torch.bfloat16,
        )
        if isinstance(res, tuple):
            res = res[0]
        if self.bias is not None:
            res = res + self.bias
        return res.view(*lead_shape, self.out_features)


def convert_linears_to_fp8(
    module: nn.Module,
    skip_names: tuple[str, ...] = (),
    *,
    static_activation: bool = False,
) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if name in skip_names:
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, FP8Linear(child, static_activation=static_activation))
            count += 1
        else:
            count += convert_linears_to_fp8(child, skip_names, static_activation=static_activation)
    return count


__all__ = ["FP8Linear", "convert_linears_to_fp8"]
