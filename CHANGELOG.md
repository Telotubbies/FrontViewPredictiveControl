# Changelog

> **Provenance:** Maintained per [SDLC.md](docs/process/SDLC.md) §13 (Keep a Changelog + Semantic Versioning `MAJOR.MINOR.PATCH` for `adas` and native libs). Entries below summarize the current `adas` branch milestones from `git log -n 10`.

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - `adas`

### Added
- **SDLC & Process** (`dbe29d4`): Adopted full [SDLC.md](docs/process/SDLC.md) covering roles, gates (G0–G6), requirements (`REQ-<AREA>-<NNN>`), design, verification, CARLA 1.0 validation, MLOps, security/licensing, safety management, and release management.
- **Roadmap & Migration Plan** (`4c76137`, `adbc8c1`): Added [ROADMAP.md](docs/design/ROADMAP.md) (REAL driving quality steps, 10 tech gaps, repo clean-up, C++/Rust migration order) and [CPP_RUST_MIGRATION.md](docs/design/CPP_RUST_MIGRATION.md).
- **REAL Programme Step 2** (`c4d5bb2`): Added PointPillars 3D LiDAR detection, U-Net ResNet-18 lane segmentation, MTR-lite learned trajectory prediction, late-fusion BEV occupancy adapters, parallel + async execution loop, NPC revive mitigation, and REAL `--so-opt` flags.
- **REAL Programme Step 1** (`1f55616`): Added `small_gicp` LiDAR scan-to-map localization, robust EKF init/reseed, faithful Python RSS envelope (`--so-opt rss`), and adapters for upcoming REAL gaps.
- **Config R & Sensor-Only Stack** (`7a770d3`, `b67bd08`, `8ced3a7`, `05e8b0c`):
  - Radar-far / own-track-lane options, VRU + lead-brake hooks, `--legal-speed-cap`, and `--behavior` (`7a770d3`).
  - ZUPT + standstill lane freeze, GNSS-bias EKF states, long map-lane hold, and haze-robust traffic-light strip reader (`b67bd08`).
  - Multi-modal lattice obstacles (`--prediction`), OSQP-smoothed lattice references (`--pjso`), and sensor-only object gating (`8ced3a7`).
  - `--lane-kappa-max` (M3 implausible lane monitor) and initial `--sensor-only` Config R with truth-leak guard, GNSS/IMU/wheel EKF, LiDAR/radar objects, and camera lights (`05e8b0c`).

### Fixed
- **RSS Lateral Safe Distance** (`9599a6c`): Added the object's lateral stopping term to RSS lateral safe distance (addressing review finding on `1f55616`).
