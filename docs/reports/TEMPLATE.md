# CARLA Evaluation Report: `<Topic / Change>`

> **Provenance:** Standardized evaluation report template per [SDLC.md](../process/SDLC.md) §8 (Validation), §3 (Top-level product requirements), and §11 (Safety status). Grounded in [leaderboard.py](../../adas/eval/leaderboard.py), [routes_v1.json](../../adas/eval/routes_v1.json), and [ROADMAP.md](../design/ROADMAP.md).
> **Report Path Convention:** `docs/reports/YYYY-MM-DD-<topic>.md`

**Status:** `[SIM-CARLA, not validated]` — Nothing in this report is road-ready.

---

## 1. Run Metadata

| Field | Value |
|---|---|
| **Date** | `YYYY-MM-DD` |
| **Commit Hash** | `<git rev-parse --short HEAD>` |
| **Branch** | `<branch name>` |
| **Operator / Role** | `<name / QA reviewer>` |
| **Simulator** | CARLA 1.0 (`-RenderOffScreen -nosound -quality-level=Low`) |
| **Configs Evaluated** | `SIM` / `REAL` (deprecated configs `A/B/C/F/R` must not be used for new reports) |
| **Route Set** | `36 non-holdout` / `4-route smoke` / `4 holdout (release only)` |
| **Seeds** | `<e.g., s1, s2 (must be >= 2 seeds or full 36-route suite; single run = anecdotal)>` |

> [!IMPORTANT]
> **Non-Determinism Rule (SDLC §8):** CARLA traffic is non-deterministic. Behaviour claims require **>= 2 seeds** or the **full 36-route suite**. A single run must be explicitly labelled **anecdotal** and cannot gate G5.
> **Threshold Integrity Rule (SDLC §8):** Acceptance thresholds are **never** lowered to pass; misses must be reported as `MISS`.

## 2. Exact Command

```bash
# Paste the exact command(s) executed, e.g.:
python -m adas.eval.leaderboard run --routes adas/eval/routes_v1.json --out runs/<dir> --host 127.0.0.1
python -m adas.eval.leaderboard summarize --routes adas/eval/routes_v1.json --out runs/<dir>
```

## 3. Route Set & Holdout Compliance

- **Development Routes (36 routes):** `adas/eval/routes_v1.json` entries with `holdout: false`.
- **Smoke Set (4 routes):** `Town01_s42`, `Town04_s99`, `Town05_s18`, `Town10_s129`.
- **Holdout Routes (4 routes, `holdout: true`):** `Town03_s10`, `Town04_s60`, `Town05_s20`, `Town10_s20`.
  - [ ] Confirmed holdout routes were **not** used for tuning or development. (Run **only** at release G6 and labelled.)

## 4. Acceptance Criteria & Results Summary

Top-level REAL done-definition ([SDLC.md](../process/SDLC.md) §3, [ROADMAP.md](../design/ROADMAP.md)):

| Metric | Target (REAL) | SIM Baseline | REAL Measured | Verdict (`PASS` / `MISS`) |
|---|---|---|---|---|
| **Route Completion** | `>= 90%` of SIM baseline | `<val>%` | `<val>%` | `<PASS/MISS>` |
| **Driving Score (DS)** | `>= 0.9 x` SIM baseline | `<val>` | `<val>` | `<PASS/MISS>` |
| **Ego-Caused Collisions** | `0` | `<n>` | `<n>` | `<PASS/MISS>` |
| **Total Collisions** | `0` (report all) | `<n>` | `<n>` | `<PASS/MISS>` |
| **Red-Light Runs** | `0` | `<n>` | `<n>` | `<PASS/MISS>` |
| **SAFE_STOP %** | `<report %>` | `<val>%` | `<val>%` | `<INFO>` |
| **max\|e_y\| (median / worst route)** | `<= 0.3 m` median / `<= 1.0 m` worst | `<med> / <max> m` | `<med> / <max> m` | `<PASS/MISS>` |
| **Loop Latency (p50 / p99)** | `p99 < 45 ms` | `<p50> / <p99> ms` | `<p50> / <p99> ms` | `<PASS/MISS>` |
| **Localization Error** | `<report m>` | `<val> m` | `<val> m` | `<INFO>` |
| **Perception Recall / Precision** | `<report>` | `<rec> / <prec>` | `<rec> / <prec>` | `<INFO>` |

## 5. Per-Route Breakdown / Outliers

| Route ID | Config | Seed | Completion | DS | Collisions | Red Lights | max\|e_y\| (m) | Loop p99 (ms) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| `Town01_s42` | `REAL` | `1` | | | | | | | |

## 6. Findings, Misses & Next Actions

- **Misses / Regressions:** `<list every miss without softening>`
- **Anomalies / Incidents:** `<link to docs/runbooks/INCIDENTS.md if applicable>`
- **G5 Gate Recommendation:** `<PASS / FAIL — reason>`
