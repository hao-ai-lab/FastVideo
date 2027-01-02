# Models

- `registry.py` parses each module's source for a module-level `EntryClass` (a
  class, or a list of name strings) and matches it against the checkpoint's
  architecture name. Set it on a new model class.
- Mirror the official reference's constructor arguments and layer choices. Do not
  "improve" them or swap in a fused layer unless the converter handles the new
  keys and shapes. The native `state_dict()` is what converters target.
- Wan lives in `wan/`; see `wan/AGENTS.md`.
