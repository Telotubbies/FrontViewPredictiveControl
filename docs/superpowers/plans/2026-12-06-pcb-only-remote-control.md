# PC B-only workflow + Claude Remote Control — plan

**Goal:** run all development (edit, pytest, CARLA, YOLO/TRT, Claude Code)
on PC B (`tg@192.168.110.104`, RTX 3080 Ti 12 GB). The user talks to
that session from anywhere through Claude Remote Control. PC A becomes
optional: a viewer or a spare.

**State on 2026-12-06:**
- Branch `project-ADAS` is pushed at `da9dadc`.
- PC B has `git` and Python 3.12 (`~/fvpc_adas_venv`), but no `node`,
  `tmux` or `claude`.
- `~/fvpc_adas` on PC B is a tar-synced copy, not a git clone.

## Rules that stay binding on PC B
- **Where to write:** only `~/fvpc_adas*`, `~/fvpc_train_venv` and
  `/tmp/fvpc_*`. No sudo or apt. Never touch `~/sacprius*`, port 3000,
  other users' CARLA, their `~/carla*` logs, or docker.
- **GPU lock:**
  - Take the lock with `mkdir /tmp/fvpc_pcb.lock` plus an `owner` file.
  - Run one CARLA job at a time:
    `-RenderOffScreen -nosound -carla-rpc-port=2000 -quality-level=Low`.
  - Start long jobs with `setsid nohup`.
- **GPU memory:**
  - CARLA and the TRT `yolo26n.engine` together can OOM: the s50
    recollect failed this way.
  - Before starting a TRT job next to CARLA, check `nvidia-smi` and
    require at least 3 GB free. Otherwise fall back to the PyTorch
    detector.
- **Project rules:**
  - New code goes only under `adas/`. Features are opt-in.
  - Identity must stay at 51/51.
  - Hold-out routes are never tuned on.
  - No training of any kind.

## Step 1 — git clone replaces tar sync
```bash
ssh tg@192.168.110.104
cd ~/fvpc_adas
git clone -b project-ADAS https://github.com/Telotubbies/FrontViewPredictiveControl.git repo
ln -s ~/fvpc_adas/models repo/models   # pretrained weights/engines stay outside git
```
- Work only in `~/fvpc_adas/repo`.
- Keep the old `~/fvpc_adas/adas` for one week as a fallback, then
  delete it.
- **Line endings:** git checks files out as LF on Linux. The
  "pipeline.py stays CRLF" rule applied only to the Windows working
  copy. On PC B, do not convert any file.
- **Push auth:** to push from PC B, use a fine-grained GitHub token that
  is scoped to this repo only, kept in `~/.git-credentials`.
  - Get the user's OK before creating it.
  - Never commit it.

## Step 2 — run the test gate on PC B
```bash
cd ~/fvpc_adas/repo
~/fvpc_adas_venv/bin/pip install pytest pyflakes   # into own venv only
~/fvpc_adas_venv/bin/python -m pytest adas/tests -p no:cacheprovider -q -o addopts=
~/fvpc_adas_venv/bin/python -m pyflakes adas
```
- **Pass:** pytest gives the same result as on PC A (1180 passed,
  1 skipped, 1 xfailed), and pyflakes reports 0.
- **Identity check:** copy `ident.py` and `cmp_ident.py` from the PC A
  scratchpad into `~/fvpc_adas/tools/`. It is outside git, so no repo
  change is needed. Then re-run the baseline on PC B, because pickles
  are not portable across OSes. That gives a new `ident_base.pkl`.

## Step 3 — Claude Code on PC B (needs user OK: writes outside `~/fvpc_*`)
- The native installer needs no node and no sudo. It writes to
  `~/.local/bin` and `~/.claude`:
  `curl -fsSL https://claude.ai/install.sh | bash`
- Log in once with `claude` and the browser flow. This uses the user's
  own claude.ai account.
- Carry over the project memory: copy this machine's
  `~/.claude/projects/e--FrontViewPredictiveControl/memory/*.md` into
  the PC B project-memory dir that Claude creates on first run.
- **Persistence:** PC B has no tmux. Use
  `setsid nohup claude remote-control > /tmp/fvpc_claude_rc.log 2>&1 &`.
  You can also start `claude` in a terminal and run `/remote-control`.
  Then connect from claude.ai or the Claude app on phone or PC.

## Step 4 — PC A role after the move
- PC A has no GPU work (ROCm is unstable).
- **Optional:** RViz or browser viewing of PC B output (`adas/ros/pc_a_view.sh`).
- **Optional:** media copy to `B:\06_Media\ADAS_CommandCenter`. On PC B,
  media goes to `~/fvpc_adas/media/` and is pulled to drive B on demand.

## Step 5 — next work queue (run from the PC B session)
1. **Fix the VRU-caution × lattice-cap deadlock**, which affects 13
   routes:
   - Cause: `a_ff=-1.5` (`adas/features/vru_caution.py`) is applied
     before the cap in `adas/sim/pipeline.py:510-515`. Then
     `speed_planner.speed_ref_step` clamps `v_ref` to 0.
   - Do it test first, behind a flag, and keep identity at 51/51.
   - Re-run p47 configs A, B and C.
2. **Improve math lane perception:**
   - This drives SAFE_STOP 22–24 % of ticks and the low route
     completion.
   - Keep it math or pretrained only. No training.

## Done when
- Steps 1–2 pass on PC B and `git pull` replaces tar sync.
- Remote Control connects and can run the pytest gate on request.
- PC A is no longer needed for any gate.
