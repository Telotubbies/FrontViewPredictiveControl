# Legacy Pre-ADAS Codebase (Frozen)

Per `docs/process/SDLC.md` and `docs/design/ROADMAP.md` (Work Stream 3, Item 1),
the original CARLA MPC lane-keeping stack (`src/`, `tests/`, `dsunet_training/`,
`telemetry/`, `config/`, `main.py`, `requirements.txt`) has been separated here.

- **Status:** Frozen — bug fixes only.
- **Active system:** `adas/` (Python reference + glue), `cpp/` (C++20 compute),
  `rust/` (Rust 2021 safety services), `configs/`, `interfaces/`, `tools/`.
