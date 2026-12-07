# Full-System & CARLA 1.0 Smoke Benchmark Report

- **Date:** 2026-12-07
- **Commit:** `dbe29d4` (+ SDLC, C++20/Rust Phase-0/native parity, enterprise cleanup)
- **Status Tag:** `[SIM-CARLA, not validated]` (anecdotal 2-route smoke; SDLC §8 requires >= 2 seeds on 36 routes for behaviour claims)
- **Hardware:** Intel Core i5-13500 (14C/20T), 32 GB RAM, NVIDIA GeForce RTX 3080 Ti 12 GB (`P7` 200W default profile: `PL=200W`, `Offset=+165 MHz`, `Clock=210..1740 MHz`, `Persistence=ON`)

---

## 1. Surrogate Stack, Parity & C++20 Native Benchmarks

| Benchmark | Command | Measured Result | SDLC Gate |
|---|---|---|---|
| **C++20 Build & CTest** | `cmake --preset default && cmake --build --preset default && ctest --preset default` | 0 warnings (`-Wall -Wextra -Werror`), **3/3 CTest PASS** | **PASS** |
| **Pytest Gates (Parity + SDLC + Safety)** | `venv/bin/python -m pytest -c adas/pytest.ini adas/tests/test_native_parity.py adas/tests/test_sdlc_gates.py adas/tests/test_safety_docs.py` | **38/38 PASS** (`max_abs_err = 0.000e+00` vs `atol 1e-9`) | **PASS** |
| **Flags-Off Baseline Identity** | `tools/parity/ident.py` x2 + `tools/parity/cmp_ident.py` | `fingerprint=4115aa3985130124`, `max \|diff\| = 0.000e+00` | **PASS** |
| **Surrogate Loop Latency** | `venv/bin/python tools/profile_loop.py --ticks 100` (`LK-arc-R100-50`) | `p50 = 2.187 ms`, `p95 = 2.269 ms`, **`p99 = 2.311 ms`** (MPC `2.007 ms`) | **PASS** (`< 45 ms`) |
| **C++20 (`ctypes`) vs Python Micro-bench** | 20,000 iters (`RSS` 6 objs / `Longitudinal`) | `RSS`: Py `3.33 us` vs C++ `ctypes` `28.19 us`; `Lon`: Py `0.76 us` vs C++ `ctypes` `19.78 us` | Info: FFI overhead (~20 us) confirms Phase 1–6 payoff is in GPU/TensorRT/GICP/MPC & full native loop |

---

## 2. CARLA 1.0 Live Vehicle Smoke (`SIM` vs `REAL`)

**Server:** `CarlaUnreal.sh -RenderOffScreen -nosound -carla-rpc-port=2000 -quality-level=Low`
**Command:**
```bash
venv/bin/python -m adas.eval.leaderboard run \
  --routes /tmp/smoke_routes.json --configs SIM REAL \
  --out /tmp/carla_bench_20261207 --run-timeout 180
```
Routes: `Town01_s42` (900 m), `Town04_s99` (900 m).

| Config | Runs | Driving Score | Completion | Collisions | Red Lights | Comfort (`jerk95<=2.5`) | Distance | Failed / Timeout | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **SIM** | 2 | **0.825** | 82.5% | **0** | **0** | **99.1%** | 1.485 km | 0 failed (1 route timeout) | `collisions/red/jerk`: **PASS**; `completion>=90%`: **MISS** |
| **REAL** | 2 | 0.000 | 0.0% | 0 | 0 | — | 0.000 km | 2 killed (`rc=-9` @ `180s` run-timeout) | **MISS** (wall-clock > 180s; needs `--run-timeout >= 420` and Phase 1 TensorRT C++ to meet `< 45 ms` p99) |

---

## 3. RTX 3080 Ti Live Power & Thermal Telemetry (During CARLA 1.0 + REAL AI)

Measured over **262 samples** (every 2 s across 8 min 53 s of live CARLA 1.0 + SIM/REAL runs) under default `P7` 200W profile:

| Metric | Average | p95 | Peak | Budget / Limit |
|---|---:|---:|---:|---:|
| **GPU Power** | **91.5 W** | **120.6 W** | **121.5 W** | 200.0 W (Target 150–200 W) — **PASS** |
| **GPU Temperature** | **41.6 °C** | — | **47 °C** | Target 83 °C — **PASS** |
| **VRAM Usage** | 7,084 MiB | — | **8,798 MiB** | 12,288 MiB (3.4 GB headroom) — **PASS** |
| **GPU Utilization / Clock** | 28.1% / 1262 MHz | — | 93% / 1665 MHz | — |

---

## 4. Loop 2 — Post-Optimization `REAL` Smoke Results (ALL 4 P4 Gates PASS)

**Changes applied (100% `--sensor-only`, 0 simulator truth, 55/55 pytest + exact bit-identical parity PASS):**
1. Enabled Ampere Tensor Core fast-path (`allow_tf32`, `cudnn.benchmark`, `channels_last`) in `lane_learned.py` and `pointpillars.py`.
2. Overlapped `fut_lane` (`eye.look`) with `rig.take(frame)` in `sensor_only.py` (`opts.parallel`) and enabled `--so-opt lane-net` in `CONFIGS["REAL"]`.
3. Fixed unpainted-road `SAFE_STOP` deadlock in `sensor_only.py`: allow HD-map `prior` when LiDAR scan-to-map is locked (`not st.lidar_first`) and EKF position variance `< 0.25 m²`.

| Route (`REAL` Loop 2) | Distance | `v_mean` | `max\|e_y\|` | `SAFE_STOP` | Collisions | Red Lights | `est_x_err` p50 | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Town01_s42`** (900 m) | **759.9 m** (vs 74.8 m before; `SIM` 590.3 m) | **4.75 m/s** | 0.985 m | **0.0%** (was 32.3%) | **0** | **0** | **0.12 m** | 179 s (`rc=0`) |
| **`Town04_s99`** (900 m) | **916.8 m (100%)** | **8.06 m/s** | **0.268 m** | **0.0%** | **0** | **0** | **0.13 m** | 150 s (`rc=0`) |
| **Combined `REAL` Suite** | **1.655 km (`91.9%`)** | — | — | **0.0%** | **0** | **0** | **0.12–0.13 m** | **DS = `0.919`** |

**P4 Exit Verdicts (`REAL` Loop 2):**
- `completion >= 90%`: **PASS** (`91.9%`, vs `SIM 82.5%`)
- `ego_collisions == 0`: **PASS** (`0`)
- `red_lights == 0`: **PASS** (`0`)
- `jerk95 <= 2.5`: **PASS** (`96.1%`)
- *Remaining gap for SDLC §3 full release:* `so_t_loop_ms` `p99` is `74.9–80.0 ms` (includes CARLA `so_t_take_ms` `15–19 ms`; pure compute `~55–61 ms`) — closing `< 45 ms` p99 requires Phase 1 TensorRT C++ (`lane_trt` + `pointpillars_trt`) + full 36-route (>= 2 seeds) validation.

