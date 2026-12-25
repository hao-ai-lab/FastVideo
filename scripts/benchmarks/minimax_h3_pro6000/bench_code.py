"""Per-component timing of one MiniMax-H3 block on the current GPU. Imported inside the Modal container."""
import json, math

import torch
import torch.nn.functional as F

HID, HEADS, HD, FFN = 5376, 56, 128, 14336


def timed(fn, iters=5, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return round(start.elapsed_time(end) / iters, 3)


def smooth_tokens(prefix_len, shape, dev, gen, noise=0.5):
    """Token features with spatial-temporal correlation (proxy for real q/k), packed [prefix | video]."""
    t, h, w = shape
    low = torch.randn(1, HEADS * HD, max(2, t // 6), max(2, h // 6), max(2, w // 6), device=dev, generator=gen)
    vid = F.interpolate(low, size=(t, h, w), mode="trilinear", align_corners=False)
    vid = vid.reshape(HEADS, HD, -1).permute(2, 0, 1)
    vid = vid + noise * torch.randn(vid.shape, device=dev, generator=gen)
    pre = torch.randn(prefix_len, HEADS, HD, device=dev, generator=gen)
    return torch.cat([pre, vid]).to(torch.bfloat16)[None]  # [1, L, H, D]


def _noisy_qkv(prefix_len, shape, dev, gen):
    q = smooth_tokens(prefix_len, shape, dev, gen)
    k = (q + 0.5 * torch.randn(q.shape, device=dev, generator=gen, dtype=torch.bfloat16)).to(torch.bfloat16)
    return q, k, torch.randn(q.shape, device=dev, generator=gen, dtype=torch.bfloat16)


def _tile(x, padded_len, untile):
    """Scatter packed [1, L, H, D] rows into the zero-padded tile buffer."""
    buf = torch.zeros((1, padded_len, *x.shape[2:]), device=x.device, dtype=x.dtype)
    buf[:, untile] = x
    return buf


def _bhsd(*tensors):
    return tuple(x.transpose(1, 2).contiguous() for x in tensors)


def _quant_qkv(fa, q, k, v):
    return fa.scale_and_quant_fp4(q), fa.scale_and_quant_fp4_permute(k), fa.scale_and_quant_fp4_transpose(v)


def _rel_l2(x, ref):
    return round(((x.float() - ref.float()).norm() / ref.float().norm()).item(), 4)


def _bench_linears(L, dev):
    from flashinfer import SfLayout, mm_fp4, nvfp4_quantize

    def quant(x, scale):
        return nvfp4_quantize(x, scale, sfLayout=SfLayout.layout_128x4, do_shuffle=False)

    unit = torch.tensor(1.0, device=dev)
    lin = {}
    for lname, n, k in (("qkv_one", 7168, HID), ("out", HID, 7168), ("fc_in", 2 * FFN, HID), ("fc_out", HID, FFN)):
        w = torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02
        gsf = (448 * 6) / w.float().abs().max()
        wq, ws = quant(w, gsf)
        alpha = (1.0 / gsf).float()
        x = torch.randn(L, k, device=dev, dtype=torch.bfloat16)
        xq, xs = quant(x, unit)
        lin[lname] = entry = {"quant_ms": timed(lambda: quant(x, unit))}
        for backend in ("cudnn", "cutlass", "auto"):
            try:
                entry[f"mm_{backend}_ms"] = timed(
                    lambda: mm_fp4(xq, wq.T, xs, ws.T, alpha, torch.bfloat16, None, backend=backend))
            except Exception as exc:  # noqa: BLE001
                entry[f"mm_{backend}_ms"] = f"ERR {type(exc).__name__}: {str(exc)[:120]}"
        entry["bf16_ms"] = timed(lambda: F.linear(x, w))
        entry["tflops_fp4_auto"] = (round(2 * L * n * k / entry["mm_auto_ms"] / 1e9, 1)
                                    if isinstance(entry["mm_auto_ms"], float) else None)
        del w, wq, ws, x, xq, xs
    return lin


def _bench_attention(prefix_segments, video_shape, L, dev, gen):
    from fastvideo.attention.backends.video_sparse_attn_h3 import _build_block_mask, _h3_tile_geometry, _pool_tiles
    from fastvideo_kernel.block_sparse_attn import block_sparse_attn as bsa64
    import attn_qat_infer.api as fa
    from attn_qat_infer.api import BLOCK_M, sageattn_blackwell, sageattn_blackwell_sparse

    _, vbs, untile, n_prefix, n_video = _h3_tile_geometry(prefix_segments, video_shape, dev, (4, 4, 4))
    n_tiles = vbs.numel()
    Lpad = n_tiles * 64
    att = {"tiles64": n_tiles, "prefix_tiles": n_prefix}
    q, k, v = _noisy_qkv(sum(prefix_segments), video_shape, dev, gen)
    g = torch.randn(q.shape, device=dev, generator=gen, dtype=torch.bfloat16) * 0.1

    def tile(x):
        return _tile(x, Lpad, untile)

    qt, kt, vt, gt = tile(q), tile(k), tile(v), tile(g)
    att["tile_scatter4_gather1_ms"] = timed(lambda: (tile(q), tile(k), tile(v), tile(g), qt[:, untile]))

    def vsa_full(sparsity=0.8):
        scores = torch.matmul(_pool_tiles(qt, vbs, 64), _pool_tiles(kt, vbs, 64).transpose(-2, -1)) / HD**0.5
        mask = _build_block_mask(scores, n_prefix, sparsity, True, ((n_prefix, n_prefix + n_video), ), (sparsity, ))
        out = bsa64(*_bhsd(qt, kt, vt), mask, vbs)[0].transpose(1, 2).contiguous()
        coarse = torch.matmul(torch.softmax(scores, dim=-1), _pool_tiles(vt, vbs, 64)).permute(0, 2, 1, 3).to(out.dtype)
        tiles = (1, n_tiles, 64, HEADS, HD)
        return (out.view(tiles) + coarse.unsqueeze(2) * gt.view(tiles)).view(1, Lpad, HEADS, HD), mask

    _, mask = vsa_full()
    att["tile_density"] = round(mask.float().mean().item(), 4)
    att["vsa_triton_total_ms"] = timed(vsa_full)
    qb, kb, vb = _bhsd(qt, kt, vt)
    att["vsa_triton_kernel_only_ms"] = timed(lambda: bsa64(qb, kb, vb, mask, vbs))

    # dense FP4 on the unpadded packed sequence
    qd, kd, vd = _bhsd(q, k, v)
    att["sage3_dense_fp4_ms"] = timed(lambda: sageattn_blackwell(qd, kd, vd), iters=3)
    # same with delta_s cached + per_block_mean=False (no 9.5 GB memset)
    zero_ds = {}

    def sage_nods(qx, kx, vx):
        QL, KL = qx.size(2), kx.size(2)
        qx, kx, vx = (F.pad(x, (0, 0, 0, -x.size(2) % BLOCK_M)).contiguous() for x in (qx, kx, vx))
        key = (qx.shape[0], qx.shape[1], kx.shape[2])
        if key not in zero_ds:
            zero_ds[key] = torch.zeros((qx.shape[0], qx.shape[1], 1, kx.shape[2]), device=dev, dtype=torch.float32)
        return fa.blockscaled_fp4_attn(*_quant_qkv(fa, qx, kx, vx), zero_ds[key], KL, False, False, True, True,
                                       None)[0][:, :, :QL]

    att["sage3_dense_fp4_no_deltas_ms"] = timed(lambda: sage_nods(qd, kd, vd), iters=3)
    dense = sageattn_blackwell(qd, kd, vd)
    att["no_deltas_max_abs_diff"] = (dense.float() - sage_nods(qd, kd, vd).float()).abs().max().item()
    Lq = qd.shape[2]
    att["dense_fp4_tflops"] = round(4 * Lq * Lq * HD * HEADS / att["sage3_dense_fp4_no_deltas_ms"] / 1e9, 1)
    if L < 30000:
        att["sdpa_bf16_dense_ms"] = timed(lambda: F.scaled_dot_product_attention(qd, kd, vd), iters=3)

    # sparse FP4 on 128x128 blocks with 64x64 quadrant masks (exact VSA tile-64 semantics)
    nt2 = n_tiles + (n_tiles % 2)
    qs, ks, vs = (F.pad(x.transpose(1, 2), (0, 0, 0, nt2 * 64 - Lpad)).contiguous() for x in (qt, kt, vt))
    q2k_idx, q2k_num, kvv, quad = fa.vsa_tile_mask_to_fp4_blocks(mask, 64, vbs, validate=True)
    att["block128_density"] = round(q2k_num.float().mean().item() / (nt2 // 2), 4)

    def sparse():
        return sageattn_blackwell_sparse(qs, ks, vs, q2k_idx, q2k_num, kvv, quad)

    att["sparse_fp4_quad_ms"] = timed(sparse)
    att["mask_to_blocks_ms"] = timed(lambda: fa.vsa_tile_mask_to_fp4_blocks(mask, 64, vbs))
    # untile selects the valid (non-pad) rows of the tile buffer
    o_fp4 = sparse()[:, :, :Lpad][:, :, untile]
    att["quad_vs_triton_rel_l2"] = _rel_l2(o_fp4, bsa64(qb, kb, vb, mask, vbs)[0][:, :, untile])
    dense = sageattn_blackwell(qd, kd, vd)
    if L < 30000:
        att["dense_fp4_vs_bf16_rel_l2"] = _rel_l2(dense, F.scaled_dot_product_attention(qd, kd, vd))
    att["quad_finite"] = bool(torch.isfinite(o_fp4).all())
    return att


@torch.no_grad()
def _bench_elementwise(L, dev):
    from fastvideo.models.dits.minimax_h3_fusions import (fused_qknorm_rope, fused_residual_gate_rmsnorm_modulate,
                                                          fused_rmsnorm_modulate, minimax_h3_swiglu)
    bf16 = {"device": dev, "dtype": torch.bfloat16}
    ew = {}
    x = torch.randn(1, L, HID, **bf16)
    br = torch.randn_like(x)
    nw = torch.randn(HID, **bf16)
    tab = [torch.randn(3, HID, **bf16) * 0.1 for _ in range(6)]
    idx = torch.randint(0, 3, (L,), device=dev)
    norm = torch.nn.RMSNorm(HID, eps=1e-6, **bf16)

    def eager_mod():
        n1 = norm(x) * (1.0 + tab[1].index_select(0, idx)) + tab[0].index_select(0, idx)
        h = x + tab[2].index_select(0, idx) * br
        n2 = norm(h) * (1.0 + tab[4].index_select(0, idx)) + tab[3].index_select(0, idx)
        return n1, n2, h + tab[5].index_select(0, idx) * br

    def fused_mod():
        n1 = fused_rmsnorm_modulate(x, nw, tab[1], tab[0], idx, 1e-6)
        h, n2 = fused_residual_gate_rmsnorm_modulate(x, br, tab[2], nw, tab[4], tab[3], idx, 1e-6)
        return n1, n2, h + tab[5].index_select(0, idx) * br

    ew["modulate_eager_ms"] = timed(eager_mod)
    ew["modulate_fused_ms"] = timed(fused_mod)
    ew["modulate_compiled_ms"] = timed(torch.compile(eager_mod))
    packed = torch.randn(1, L, 2 * FFN, **bf16)

    def eager_swiglu():
        a, b = packed.chunk(2, dim=-1)
        return a * F.silu(b)

    ew["swiglu_eager_ms"] = timed(eager_swiglu)
    ew["swiglu_fused_ms"] = timed(lambda: minimax_h3_swiglu(packed))
    del packed
    qq = torch.randn(1, L, HEADS, HD, **bf16)
    cos, sin = torch.randn(L, 96, **bf16), torch.randn(L, 96, **bf16)
    qn = torch.nn.RMSNorm(HD, eps=1e-6, **bf16)

    def eager_rope():
        outs = []
        for t in (qq, qq):
            t = qn(t)
            rot, pas = t[..., :96], t[..., 96:]
            c, s = cos[None, :, None, :], sin[None, :, None, :]
            a, b = rot.chunk(2, dim=-1)
            outs.append(torch.cat((rot * c + torch.cat((-b, a), -1) * s, pas), -1).contiguous())
        return outs

    ew["qknorm_rope_eager_ms"] = timed(eager_rope)
    ew["qknorm_rope_fused_ms"] = timed(lambda: [fused_qknorm_rope(qq, qn.weight, cos, sin, 1e-6) for _ in range(2)])
    return ew


def run(shapes):
    # Imported by the sections below; resolve everything first so a missing kernel fails before any timing.
    from flashinfer import SfLayout, mm_fp4, nvfp4_quantize  # noqa: F401
    from fastvideo.attention.backends.video_sparse_attn_h3 import (  # noqa: F401
        _build_block_mask, _h3_tile_geometry, _pool_tiles)
    from fastvideo_kernel.block_sparse_attn import block_sparse_attn  # noqa: F401
    from fastvideo.models.dits.minimax_h3_fusions import (  # noqa: F401
        fused_qknorm_rope, fused_residual_gate_rmsnorm_modulate, fused_rmsnorm_modulate, minimax_h3_swiglu)
    from attn_qat_infer.api import BLOCK_M, sageattn_blackwell, sageattn_blackwell_sparse  # noqa: F401

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(0)
    report = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__}
    for name, prefix_segments, video_shape in shapes:
        prefix_segments, video_shape = tuple(prefix_segments), tuple(video_shape)
        L = sum(prefix_segments) + math.prod(video_shape)
        torch.cuda.empty_cache()
        report[name] = {"tokens": L, "linear": _bench_linears(L, dev),
                        "attention": _bench_attention(prefix_segments, video_shape, L, dev, gen),
                        "elementwise": _bench_elementwise(L, dev)}
        print("BENCH", name, json.dumps(report[name]), flush=True)
    return report


def check_tile64():
    """Exact semantics check of the quadrant path on small H3-style layouts."""
    from fastvideo.attention.backends.video_sparse_attn_h3 import _build_block_mask, _h3_tile_geometry, _pool_tiles
    import attn_qat_infer.api as fa
    from attn_qat_infer.api import sageattn_blackwell, sageattn_blackwell_sparse

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1)
    out = {}
    cases = [("odd_tiles", (77, 46), (9, 6, 10), 64), ("even_tiles", (64, 40), (8, 8, 8), 64),
             ("tile256", (100, 70), (8, 8, 16), 256)]
    for name, prefix, vshape, tt in cases:
        shape = {64: (4, 4, 4), 256: (4, 8, 8)}[tt]
        _, vbs, untile, n_prefix, n_video = _h3_tile_geometry(prefix, vshape, dev, shape)
        n_tiles = vbs.numel()
        Lpad = n_tiles * tt
        L = sum(prefix) + math.prod(vshape)
        qkv = [torch.randn(1, L, 4, HD, device=dev, generator=gen, dtype=torch.bfloat16) for _ in range(3)]
        qt, kt, vt = _bhsd(*(_tile(x, Lpad, untile) for x in qkv))
        scores = torch.matmul(_pool_tiles(qt.transpose(1, 2), vbs, tt),
                              _pool_tiles(kt.transpose(1, 2), vbs, tt).transpose(-2, -1))
        mask = _build_block_mask(scores, n_prefix, 0.8, True, ((n_prefix, n_prefix + n_video), ), (0.8, ))
        q2k_idx, q2k_num, kvv, quad = fa.vsa_tile_mask_to_fp4_blocks(mask, tt, vbs, validate=True)
        pad = q2k_idx.shape[2] * 128 - Lpad
        o = sageattn_blackwell_sparse(*(F.pad(x, (0, 0, 0, pad)).contiguous() for x in (qt, kt, vt)),
                                      q2k_idx, q2k_num, kvv, quad)[:, :, :Lpad]
        tok_tile = torch.arange(n_tiles, device=dev).repeat_interleave(tt)
        tok_valid = torch.zeros(Lpad, dtype=torch.bool, device=dev)
        tok_valid[untile] = True
        tm = mask[:, :, tok_tile][:, :, :, tok_tile] & tok_valid[None, None, None, :]
        ref = F.scaled_dot_product_attention(qt.float(), kt.float(), vt.float(), attn_mask=tm)[:, :, untile]
        o = o[:, :, untile]
        # FP4 noise floor: dense FP4 vs dense fp32 on the same valid tokens
        qv, kv_, vv = (x[:, :, untile].contiguous() for x in (qt, kt, vt))
        out[name] = {
            "tiles": n_tiles, "density": round(mask.float().mean().item(), 3), "rel_l2": _rel_l2(o, ref),
            "dense_fp4_rel_l2_floor": _rel_l2(sageattn_blackwell(qv, kv_, vv), F.scaled_dot_product_attention(
                qv.float(), kv_.float(), vv.float())),
            "cosine": round(F.cosine_similarity(o.float().flatten(), ref.flatten(), dim=0).item(), 5),
            "finite": bool(torch.isfinite(o).all()),
        }
        if tt == 64:
            from fastvideo_kernel.block_sparse_attn import block_sparse_attn as bsa64
            out[name]["triton_bf16_rel_l2"] = _rel_l2(bsa64(qt, kt, vt, mask, vbs)[0][:, :, untile], ref)
        print("CHECK", name, json.dumps(out[name]), flush=True)
    return out


def density_study(prefix_segments=(256, 810), video_shape=(72, 24, 42)):
    """Block densities each kernel granularity would compute, and FP4 sparse timing at 0.8 / 0.9."""
    from fastvideo.attention.backends.video_sparse_attn_h3 import _build_block_mask, _h3_tile_geometry, _pool_tiles
    import attn_qat_infer.api as fa

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(0)
    prefix_segments, video_shape = tuple(prefix_segments), tuple(video_shape)
    _, vbs, untile, n_prefix, n_video = _h3_tile_geometry(prefix_segments, video_shape, dev, (4, 4, 4))
    n_tiles = vbs.numel()
    Lpad = n_tiles * 64
    qt, kt, vt = (_tile(x, Lpad, untile) for x in _noisy_qkv(sum(prefix_segments), video_shape, dev, gen))
    scores = torch.matmul(_pool_tiles(qt, vbs, 64), _pool_tiles(kt, vbs, 64).transpose(-2, -1))
    nt2 = n_tiles + n_tiles % 2
    rows = nt2 * 64
    qs, ks, vs = (F.pad(x, (0, 0, 0, 0, 0, rows - Lpad)).contiguous() for x in (qt, kt, vt))
    out = {}
    for sparsity in (0.8, 0.9):
        mask = _build_block_mask(scores, n_prefix, sparsity, True, ((n_prefix, n_prefix + n_video), ), (sparsity, ))
        m = F.pad(mask, (0, nt2 - n_tiles, 0, nt2 - n_tiles), value=False)
        B, H = m.shape[:2]
        half = nt2 // 2
        idx, num, kvv, quad = fa.vsa_tile_mask_to_fp4_blocks(mask, 64, vbs)

        def bshd():
            ds = fa._zero_delta_s(1, HEADS, rows, dev)
            return fa.blockscaled_fp4_attn_sparse(*_quant_qkv(fa, *(x.transpose(1, 2) for x in (qs, ks, vs))), ds, rows,
                                                  idx, num, kvv, quad, False, True, True, None)[0]

        d = {"tile64x64": m.float().mean().item(),
             "q128_k64": m.view(B, H, half, 2, nt2).any(3).float().mean().item(),
             "q64_k128": m.view(B, H, nt2, half, 2).any(4).float().mean().item(),
             "q128_k128": m.view(B, H, half, 2, half, 2).any(5).any(3).float().mean().item(),
             "sparse_fp4_quad_ms": timed(bshd, iters=3)}
        out[str(sparsity)] = {key: round(val, 4) for key, val in d.items()}
        print("DENSITY", sparsity, json.dumps(out[str(sparsity)]), flush=True)
    out["dense_fp4_bshd_ms"] = timed(lambda: fa.sageattn_blackwell(*(x.transpose(1, 2) for x in (qs, ks, vs))), iters=2)
    return out
