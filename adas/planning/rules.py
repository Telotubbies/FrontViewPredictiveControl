"""[SIM-SURROGATE] Jurisdiction traffic rules that gate the tactical planner.

Every value here is a design target transcribed from regulation / statute text, or a PROPOSED
surrogate where the source gives no single number. Nothing in this module is a claim of
compliance with, or certification against, any rule; the planner output is "aligned with" the
cited text at best.

Coordinate convention (CARLA-style left-handed frame, the same one used by behavior.py):
  * x forward, y RIGHT, psi clockwise;
  * a lane index k means the lateral offset k * lane_width from the reference path centreline,
    so lane +1 is the lane to the RIGHT and a manoeuvre direction +1 moves the ego right;
  * e_y > 0 means the ego is right of the lane centre and kappa > 0 is a right-hand curve.
`RulesConfig.overtake_side` follows exactly that convention: +1 = overtake on the right.

Sources (design targets, not compliance claims):
  * Thailand keeps left and overtakes on the RIGHT; the Land Traffic Act B.E. 2522 (1979)
    s.44-49 governs overtaking and lane use. The mapping "keeps left -> overtake side +1 (right)"
    is a PROPOSED encoding of that text.
  * Thailand, Land Traffic Act B.E. 2522 s.36: a driver must signal at least 30 m before changing
    direction (enforced by behavior.py as `d_signal_min`, default 30 m).
  * Thailand speed limits: 120 km/h on designated motorways (secondary source; recorded as
    MOTORWAY_KMH and NOT asserted as the legal limit of any specific road). The PROPOSED default
    for other roads is 90 km/h. This datum is carried for the speed planner / HMI; the tactical
    planner does not enforce it.
  * A solid lane line forbids crossing it, so `solid_line_blocks_lc` defaults to True (PROPOSED
    surrogate for the marking rules).
"""
from __future__ import annotations

from dataclasses import dataclass

KMH_TO_MS = 1.0 / 3.6

TH_OVERTAKE_SIDE = 1          # +1 = right: Thailand keeps left, overtakes on the right
EU_OVERTAKE_SIDE = -1         # -1 = left: representative right-hand-traffic jurisdiction
MOTORWAY_KMH = 120.0          # [km/h] Thailand, designated motorways (secondary source)
DEFAULT_V_LEGAL_KMH = 90.0    # [km/h] PROPOSED default for non-motorway roads


@dataclass(frozen=True, slots=True)
class RulesConfig:
    """Jurisdiction rules read by the behaviour planner. All values are design targets."""
    jurisdiction: str = "TH"                     # PROPOSED default jurisdiction
    overtake_side: int = TH_OVERTAKE_SIDE        # +1 right / -1 left (y right, lane +1 = right)
    solid_line_blocks_lc: bool = True            # a solid line on the crossed side blocks a change
    v_legal_max: float = DEFAULT_V_LEGAL_KMH     # [km/h] PROPOSED datum, not enforced

    def __post_init__(self) -> None:
        if self.overtake_side not in (-1, 1):
            raise ValueError(f"overtake_side must be -1 or +1, got {self.overtake_side!r}")
        if not self.v_legal_max > 0.0:
            raise ValueError(f"v_legal_max must be > 0, got {self.v_legal_max!r}")


def rules_for(jurisdiction: str) -> RulesConfig:
    """Known jurisdictions: "TH" (keeps left, overtakes right) and "EU" (keeps right).

    "EU" is a PROPOSED representative of right-hand-traffic rules with overtaking on the left; it
    is not a harmonised EU speed limit and reuses the PROPOSED 90 km/h default. Unknown
    jurisdictions raise instead of silently guessing a side.
    """
    key = jurisdiction.strip().upper()
    if key == "TH":
        return RulesConfig(key, TH_OVERTAKE_SIDE, True, DEFAULT_V_LEGAL_KMH)
    if key == "EU":
        return RulesConfig(key, EU_OVERTAKE_SIDE, True, DEFAULT_V_LEGAL_KMH)
    raise ValueError(f"unknown jurisdiction {jurisdiction!r} (known: 'TH', 'EU')")


def legal_speed_ms(cfg: RulesConfig) -> float:
    """v_legal_max converted to m/s (the stack works in SI)."""
    return cfg.v_legal_max * KMH_TO_MS
