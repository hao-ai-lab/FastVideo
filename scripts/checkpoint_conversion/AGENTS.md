# Checkpoint converters

- The native component's `state_dict()` is the target. Map official keys to it in
  `param_names_mapping` on the arch config, splitting or fusing QKV and packed
  MLPs as needed; do not rename inside the model.
- List skipped keys (EMA, optimizer, logvar, dynamic buffers) in a constant with a
  reason each.
- A precision cast needs an fp32 allowlist and parity for every variant
  (`.agents/lessons/2026-05-07_conversion-cast-bf16-suffix-allowlist.md`).
- Run a parity smoke test against the official reference and report it. CI does
  not run `tests/local_tests/`.
- Never push to Hugging Face before that test passes.
