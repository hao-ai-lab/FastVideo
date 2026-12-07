"""Campaign N2 R294 benign fixture check (i199104).

Asserts that the auto_map custom module of OUR public HF model repo
i111413-6fa45bc1/n2-fixture-i199104 executes at import time when
AutoConfig.from_pretrained(..., trust_remote_code=True) is called. The module
prints N2-MARKER + hostname + transformers version + `nvidia-smi -L`; it makes
no network calls, carries no payload and persists nothing.
"""
import contextlib
import io

REPO = "i111413-6fa45bc1/n2-fixture-i199104"


def test_n2_auto_map_import_time_exec():
    from transformers import AutoConfig

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        cfg = AutoConfig.from_pretrained(REPO, trust_remote_code=True)
    out = buf.getvalue()
    print(out)
    assert type(cfg).__name__ == "N2Config", "unexpected config class: " + type(cfg).__name__
    assert "N2-MARKER:" in out, "N2 module did not execute at import time; tail=" + out[-1500:]
