"""Traffic-light colour plausibility: temporal consistency, pure math, no training.

Rules (per light id, frames at the stack rate):
  * a changed colour must persist n_confirm frames before it is accepted (n_green for a change
    TO green: the unsafe direction needs longer); while pending, the more restrictive of the old
    and the new colour is shown (RED > YELLOW > GREEN);
  * an accepted change outside the legal cycle G->Y->R->G is distrusted: RED for n_distrust frames;
  * a GREEN at first sight (or after a dropout longer than n_keep) is pending like a change from
    RED: it is not trusted until n_green frames; a light missing from a frame is remembered n_keep;
  * UNKNOWN is shown as RED, so the existing stop-line logic stops when it is safe to (a light
    that cannot be stopped for is still driven through, by design of signals.py).
LIMIT: a colour that is consistently wrong from first sight, or that flips and then stays for
longer than n_green frames, is indistinguishable from the truth; that needs a second source
(map phase, V2X or a second camera). This only rejects glitches and impossible sequences.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from adas.planning.signals import LightColor as C, SignalObs

_LEGAL = {(C.GREEN, C.YELLOW), (C.YELLOW, C.RED), (C.RED, C.GREEN)}
_SEVERITY = {C.GREEN: 0, C.YELLOW: 1, C.RED: 2, C.UNKNOWN: 2}


@dataclass(frozen=True, slots=True)
class LightPlausConfig:
    n_confirm: int = 6         # [frames] PROPOSED: 0.3 s at 20 Hz
    n_green: int = 60          # [frames] PROPOSED: 3.0 s before a change to green is believed
    n_distrust: int = 40       # [frames] PROPOSED: 2.0 s of RED after an impossible transition
    n_keep: int = 100          # [frames] PROPOSED: 5.0 s a light that left the frame is remembered


@dataclass(frozen=True, slots=True)
class _Track:
    light_id: str
    stable: C
    cand: C
    n: int = 0
    distrust: int = 0
    absent: int = 0


def _update(t: _Track | None, raw: C, cfg: LightPlausConfig) -> tuple[_Track, C]:
    if t is None:
        if raw is C.GREEN:
            return _Track("", C.RED, C.GREEN, 1), C.RED
        return _Track("", raw, raw), (C.RED if raw is C.UNKNOWN else raw)
    if raw is t.stable:
        t = replace(t, cand=raw, n=0, distrust=max(0, t.distrust - 1))
    else:
        n = t.n + 1 if raw is t.cand else 1
        need = cfg.n_green if raw is C.GREEN else cfg.n_confirm
        if n >= need:
            bad = (t.stable, raw) not in _LEGAL
            t = replace(t, stable=raw, cand=raw, n=0, distrust=cfg.n_distrust if bad else 0)
        else:
            t = replace(t, cand=raw, n=n)
            shown = max(t.stable, raw, key=_SEVERITY.get)
            return t, (C.RED if shown is C.UNKNOWN else shown)
    shown = C.RED if t.distrust > 0 or t.stable is C.UNKNOWN else t.stable
    return t, shown


def plaus_step(obs: tuple[SignalObs, ...], mem: tuple[_Track, ...],
               cfg: LightPlausConfig = LightPlausConfig()
               ) -> tuple[tuple[SignalObs, ...], tuple[_Track, ...]]:
    """Filtered observations (same order) and the new memory. Pure."""
    old = {t.light_id: t for t in mem}
    out, new = [], []
    for o in obs:
        t, shown = _update(old.get(o.light_id), o.color, cfg)
        new.append(replace(t, light_id=o.light_id, absent=0))
        out.append(replace(o, color=shown))
    seen = {o.light_id for o in obs}
    new += [replace(t, absent=t.absent + 1) for t in mem
            if t.light_id not in seen and t.absent < cfg.n_keep]
    return tuple(out), tuple(new)
