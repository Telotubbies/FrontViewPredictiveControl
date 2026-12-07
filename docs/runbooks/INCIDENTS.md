# Operations & Training Incident Log

> **Provenance:** Maintained per [SDLC.md](../process/SDLC.md) §14 ("Incidents (crash, frozen NPCs, OOM): note in `docs/runbooks/INCIDENTS.md` with cause and fix"). Grounded in [ROADMAP.md](../design/ROADMAP.md), [TRAINING.md](../design/TRAINING.md), and commit `c4d5bb2`.

---

## Incident Template

```markdown
### INC-YYYY-MM-DD-NN: <Short Title>
- **Date / Component:** `YYYY-MM-DD` / `<CARLA | training | eval | stack>`
- **Symptom:** `<Observable failure, error message, or metric anomaly>`
- **Root Cause:** `<Confirmed or suspected cause>`
- **Mitigation / Fix:** `<Immediate workaround + permanent fix / commit>`
- **Status:** `Open` / `Mitigated` / `Resolved`
```

---

## Known Incidents

### INC-2026-12-06-01: Frozen NPCs Across Multi-Route CARLA Runs
- **Date / Component:** `2026-12-06` / `CARLA 1.0 Traffic Manager`
- **Symptom:** NPC vehicles freeze in place after multiple consecutive evaluation runs against a long-lived CARLA 1.0 server, skewing traffic density and collision/completion metrics.
- **Root Cause:** CARLA 1.0 Traffic Manager / actor state degrades over repeated episode resets without a server restart.
- **Mitigation / Fix:**
  - **Code mitigation:** NPC revive logic landed in `c4d5bb2` (`feat(adas): REAL programme step 2`).
  - **Ops mitigation:** Restart the CARLA server every few runs ([SDLC.md](../process/SDLC.md) §14, [RUNBOOK_SIM_REAL_TRAIN.md](RUNBOOK_SIM_REAL_TRAIN.md)).
- **Status:** `Mitigated`

### INC-2026-12-06-02: Second CARLA Server OOM on 12 GB VRAM
- **Date / Component:** `2026-12-06` / `RTX 3080 Ti (12 GB VRAM)`
- **Symptom:** Launching a second CARLA 1.0 server (or running CARLA alongside heavy TensorRT/PyTorch training) triggers GPU out-of-memory (OOM) crashes ([ROADMAP.md](../design/ROADMAP.md) Work Stream 1 Step 6).
- **Root Cause:** Each CARLA 1.0 server plus perception models exceeds the 12 GB VRAM budget of the RTX 3080 Ti.
- **Mitigation / Fix:** Enforce single-server GPU lock ([SDLC.md](../process/SDLC.md) §14): check `nvidia-smi` before jobs, allow at most one CARLA server per GPU, and stop CARLA before training. Multi-server throughput requires a second machine (PC B).
- **Status:** `Mitigated`

### INC-2026-12-06-03: PointPillars Fine-Tuning CUDA Assert at Epoch 12
- **Date / Component:** `2026-12-06` / `adas/train/lidar_det.py` (PointPillars)
- **Symptom:** Fine-tuning PointPillars (`zhulf0804` KITTI epoch 160 init, 24 CARLA drives, walkers oversampled 4x, BN frozen, `lr=1e-4`) crashed in epoch 12 with a CUDA device-side assert ([TRAINING.md](../design/TRAINING.md)).
- **Root Cause:** Unhandled edge-case tensor/index condition in epoch 12 during CARLA fine-tuning.
- **Mitigation / Fix:** Best validation checkpoint prior to the crash was preserved at `~/fvpc_models/pointpillars/carla_ft.pth` (val precision 0.64, recall 0.67, centre error 0.19 m) and registered in [models/manifest.yaml](../../models/manifest.yaml). Root-cause fix in `adas/train/lidar_det.py` remains open before the next retraining cycle.
- **Status:** `Mitigated` (best checkpoint kept; training script fix pending)
