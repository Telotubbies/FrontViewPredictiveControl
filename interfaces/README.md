# ADAS Message Contracts (`interfaces/`)

Single source of truth for all cross-language data contracts between Python (`adas/`), C++20 (`cpp/`), and Rust (`rust/`).

## Policy (SDLC §4 & CPP_RUST_MIGRATION §2.3)

1. **Define once, generate everywhere.** All shared message schemas live under `interfaces/msg/*.fbs`. Hand-written duplicate structs across Python, C++, and Rust are forbidden.
2. **SI units and documented frames.** All quantities use SI units (`m`, `s`, `rad`, `m/s`, `m/s^2`, `1/m`). Path-frame coordinates follow the Frenet convention: `s` forward along the reference path, `e_y` (or `y_rel`) lateral right-positive, and `e_psi` heading error (CARLA left-handed convention: `y` right, `yaw` clockwise).
3. **Breaking changes.** Any breaking schema change (renaming/removing fields or changing enum ordinals) requires an ADR in `docs/adr/` and a message schema version bump.

## Code Generation Commands

Install `flatc` (FlatBuffers compiler, e.g. `v24.3.25` in `docker/dev.Dockerfile`) and run from the repository root:

### C++20 (`cpp/adas_core/include/adas/msg/`)

```bash
flatc --cpp --cpp-std c++17 --scoped-enums -o cpp/adas_core/include/adas/msg/ interfaces/msg/adas_core.fbs
```

### Rust (`rust/adas-supervisor/src/generated/` or shared crate)

```bash
flatc --rust -o rust/generated/ interfaces/msg/adas_core.fbs
```

### Python (`adas/core/generated/`)

```bash
flatc --python -o adas/core/generated/ interfaces/msg/adas_core.fbs
```

## Schema Inventory

| File | Description | Primary Consumers |
|---|---|---|
| `interfaces/msg/adas_core.fbs` | Core runtime messages: `EgoState`, `LanePoly`, `Obstacle3D`, `ControlCmd`, `SafetyStatus`, `SupervisorState` | `adas/`, `cpp/adas_*`, `rust/adas-*` |
