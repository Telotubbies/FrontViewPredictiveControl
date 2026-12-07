# Model Registry (`models/`)

Per `docs/process/SDLC.md` §5 and §9:
- **No model weights (`.pt`, `.pth`, `.onnx`, `.engine`) are committed to git.**
- Local weights live in `~/fvpc_models/` and are tracked by metadata + SHA-256 in
  [`models/manifest.yaml`](manifest.yaml).
- Promotion to `REAL` requires offline validation improvement **and** zero regression
  on the 4-route CARLA smoke suite (SDLC §9).
- Only MIT / BSD / Apache licenses (or dynamically linked LGPL recorded in
  `docs/design/OPEN_SOURCE_COMPONENTS.md`) are permitted in the online path.
