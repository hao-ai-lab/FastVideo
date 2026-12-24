"""The VSA2 training kernel (fastvideo-kernel/vsa2_train) through its autograd wrapper, against the fp32 reference.

Needs an sm_100a or sm_103a GPU (B200 / GB200, B300); the first test builds the extension (about 20 s). The kernel's
own checks are vsa2_train/tools/bench.py (the five workloads) and vsa2_train/tools/edge.py (any other input); these
tests cover the wrapper: the outputs and gradients it returns, its layout, and that it calls the same kernels as `run`.
"""

import importlib.util
import json
import math
import os
import sys
import types

import pytest
import torch

PACKAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vsa2_train")

_on_vsa2_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="the VSA2 training kernel is built for sm_100a or sm_103a (B200 / GB200, B300)",
)


def _vsa2_train():
    module = sys.modules.get("vsa2_train")
    if module is None:
        module_spec = importlib.util.spec_from_file_location("vsa2_train", os.path.join(PACKAGE, "vsa2_train.py"))
        module = importlib.util.module_from_spec(module_spec)
        sys.modules["vsa2_train"] = module
        try:
            module_spec.loader.exec_module(module)
        except BaseException:
            del sys.modules["vsa2_train"]
            raise
    return module


def _load(rel_path, name):
    return _vsa2_train()._own(os.path.join(PACKAGE, rel_path), name)


def _step(inputs):
    """The wrapper's forward and backward on run()'s inputs: out, selection, dq, dk, dv, dgate."""
    vsa2_attention = _vsa2_train().vsa2_attention

    q, k, v, gate, dout, t, h, w, text, topk = inputs
    leaves = [x.detach().clone().requires_grad_() for x in (q, k, v, gate)]
    out, selection = vsa2_attention(*leaves, t, h, w, text, topk)
    out.backward(dout)
    return (out.detach(), selection, *(x.grad for x in leaves))


def _passes(x, ref, atol, rtol):
    """Every judged (non-NaN) element within atol + rtol |ref|, and every element finite."""
    judged = ~torch.isnan(ref)
    x, ref = x.float(), ref.float()
    return bool(torch.isfinite(x).all()) and bool(((x - ref).abs() <= atol + rtol * ref.abs())[judged].all())


def test_helper_imports_are_isolated_from_other_kernels(monkeypatch):
    wan_pkg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "wan22_vae_decode")
    monkeypatch.syspath_prepend(wan_pkg)
    monkeypatch.syspath_prepend(os.path.join(wan_pkg, "tools"))
    monkeypatch.setitem(sys.modules, "reference", types.ModuleType("reference"))
    monkeypatch.setitem(sys.modules, "spec", types.ModuleType("spec"))
    monkeypatch.setitem(sys.modules, "edge", types.ModuleType("edge"))

    reference = _load("reference.py", "reference")
    spec = _load(os.path.join("tools", "spec.py"), "spec")
    edge = _load(os.path.join("tools", "edge.py"), "edge")
    assert hasattr(reference, "Layout")
    assert "s8" in spec.WORKLOADS
    lay = reference.Layout(16, (4, 4, 8))
    inputs = edge.make_inputs(lay, 1, 1, 1, 1.0, 0, "cpu")
    assert inputs[0].shape == (1, 1, lay.blocks * reference.ROWS, spec.HEAD_DIM)


def test_module_uses_per_process_build_dir_and_shared_cache(monkeypatch, tmp_path):
    vsa2_train = _vsa2_train()
    loader = _load(os.path.join("tools", "loader.py"), "loader")
    seen = []

    def fake_load(solution_dir, build_dir=None, chdir=True, cache=None, **_kwargs):
        seen.append((solution_dir, build_dir, chdir, cache))
        return types.SimpleNamespace(module=object())

    monkeypatch.setenv("VSA2_TRAIN_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(loader, "load", fake_load)
    vsa2_train._module.cache_clear()
    try:
        vsa2_train._module()
    finally:
        vsa2_train._module.cache_clear()
    assert len(seen) == 1
    _, build_dir, chdir, cache = seen[0]
    assert chdir is False
    assert os.path.dirname(build_dir) == str(tmp_path)
    assert f"-{os.getpid()}-" in os.path.basename(build_dir)
    assert cache == os.path.join(str(tmp_path), "cache")
    assert os.path.isdir(cache)


def test_loader_stage_stamp_includes_toolchain(monkeypatch, tmp_path):
    loader = _load(os.path.join("tools", "loader.py"), "loader")
    sol_dir = tmp_path / "solution"
    sol_dir.mkdir()
    (sol_dir / "solution.json").write_text(
        json.dumps({
            "languages": ["cuda_cpp"],
            "entry_point": "binding.cpp::run",
            "destination_passing_style": True,
        }),
        encoding="utf-8",
    )
    (sol_dir / "binding.cpp").write_text("// stub\n", encoding="utf-8")
    build_dir = tmp_path / "build"
    build_dir.mkdir()

    tools_v1 = {"torch": ["2.7.0", "12.8", "/a"], "python": "3.12"}
    tools_v2 = {"torch": ["2.8.0", "12.9", "/b"], "python": "3.12"}
    spec_data, files = loader.read(str(sol_dir))
    flags = loader.compile_flags(spec_data, "sm_100a")
    (build_dir / f"{loader.MODULE}.so").write_bytes(b"stub")
    (build_dir / loader.STAMP).write_text(loader.cache_key(spec_data, files, flags, "sm_100a", tools_v1),
                                          encoding="utf-8")

    monkeypatch.setattr(loader, "toolchain", lambda: tools_v1)
    reused_dir, _, seconds = loader.stage(str(sol_dir), build_dir=str(build_dir), arch="sm_100a")
    assert reused_dir == str(build_dir) and seconds is None

    rebuilt = []

    def fake_run(*_args, **_kwargs):
        rebuilt.append(True)
        (build_dir / f"{loader.MODULE}.so").write_bytes(b"rebuilt")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(loader, "toolchain", lambda: tools_v2)
    monkeypatch.setattr(loader.subprocess, "run", fake_run)
    _, _, seconds = loader.stage(str(sol_dir), build_dir=str(build_dir), arch="sm_100a")
    assert rebuilt == [True] and seconds is not None


@pytest.mark.parametrize("mode", ["fail", "error"])
def test_bench_exits_nonzero_on_failed_or_errored_workload(monkeypatch, tmp_path, mode):
    bench = _load(os.path.join("tools", "bench.py"), "bench")
    spec = _load(os.path.join("tools", "spec.py"), "spec")
    out_json = tmp_path / "report.json"

    class FakeSolution:
        language = "cuda_cpp"
        languages = ["cuda_cpp"]
        dps = True
        entry = "binding.cpp::run"
        build_seconds = None

        def __call__(self, *_inputs):
            if mode == "error":
                raise RuntimeError("boom")
            return (torch.zeros(1), )

    monkeypatch.setattr(bench.audit, "rule_table", lambda _r: [])
    monkeypatch.setattr(bench.audit, "check", lambda _s, _r: [])
    monkeypatch.setattr(bench.bounds, "workload_bounds", lambda _s, _w: ({}, None, None))
    monkeypatch.setattr(bench, "load_reference", lambda _p: object())
    monkeypatch.setattr(bench.loader, "load", lambda *_a, **_kw: FakeSolution())
    monkeypatch.setattr(bench.loader, "cache_dir", lambda: None)
    monkeypatch.setattr(bench.spec, "make_inputs", lambda *_a: [torch.zeros(1)])
    monkeypatch.setattr(bench, "expected", lambda *_a: [torch.ones(1)])
    monkeypatch.setattr(bench, "compare", lambda *_a: [("out", False, 0.0, 1.0, "")])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(sys, "argv",
                        ["bench.py", "--workload", next(iter(spec.WORKLOADS)), "--no-time", "--json", str(out_json)])

    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 1
    assert out_json.is_file()


@_on_vsa2_gpu
def test_s8_against_reference():
    reference = _load("reference.py", "reference")
    spec = _load(os.path.join("tools", "spec.py"), "spec")

    inputs = spec.make_inputs("s8", 0, "cuda")
    out, selection, dq, dk, dv, dgate = _step(inputs)
    ref = reference.run(*inputs, outputs=(out, selection))
    ref_out, ref_sel, _, ref_dq, ref_dk, ref_dv, ref_dgate = ref

    tol = spec.WORKLOADS["s8"]
    atol, rtol = tol["atol"], tol["rtol"]
    judged = ~torch.isnan(ref_sel)
    assert bool((selection[judged] == ref_sel[judged]).all()), "selection differs away from the threshold"
    assert _passes(out, ref_out, atol, rtol), "out"
    assert _passes(dgate, ref_dgate, atol, rtol), "dgate"
    for name, x, r in (("dq", dq, ref_dq), ("dk", dk, ref_dk), ("dv", dv, ref_dv)):
        assert _passes(x, r, tol["outputs"][name]["atol"], rtol), name


@_on_vsa2_gpu
@pytest.mark.parametrize("thw,text,topk,heads,batch", [((9, 10, 21), 130, 3, 2, 2), ((5, 8, 16), 0, 0, 3, 1)])
def test_wrapper_runs_the_kernels_of_run(thw, text, topk, heads, batch):
    """On a layout off the workloads (an odd latent, a partial text block or none, topk 0), the wrapper gives what
    `run` gives, writes zeros on the padding rows and nothing that is not finite."""
    edge = _load(os.path.join("tools", "edge.py"), "edge")
    reference = _load("reference.py", "reference")

    lay = reference.Layout(text, thw)
    inputs = edge.make_inputs(lay, heads, batch, topk, 1.0, 1, "cuda")
    out, selection, dq, dk, dv, dgate = _step(inputs)

    q = inputs[0]
    s, nv = q.shape[2], lay.video_blocks
    expect = [torch.empty_like(q), torch.empty(batch, heads, nv, nv, device=q.device),
              torch.empty(batch, heads, s, device=q.device)] + [torch.empty_like(q) for _ in range(4)]
    _vsa2_train()._module().run(*inputs, *expect)
    run_out, run_sel, _, run_dq, run_dk, run_dv, run_dgate = expect

    assert torch.equal(selection, run_sel)
    assert torch.equal(out, run_out)
    # dQ is reduced across key blocks in no fixed order: equal up to the last bf16 bit.
    for x, r in ((dq, run_dq), (dk, run_dk), (dv, run_dv), (dgate, run_dgate)):
        assert bool(torch.isfinite(x).all())
        assert float((x.float() - r.float()).abs().max()) <= 1e-2

    padding = ~reference.row_valid(lay, q.device).reshape(-1)
    for x in (out, dq, dk, dv, dgate):
        assert float(x[:, :, padding].abs().max()) == 0.0
    assert selection.shape == (batch, heads, nv, nv) and math.isclose(float(selection.max()), 1.0)
