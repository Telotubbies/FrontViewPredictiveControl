"""Deterministic flags-off surrogate baseline runner and fingerprinter.

Purpose:
    Executes a fixed set of ``adas.sim`` surrogate scenarios with all opt-in
    feature flags disabled (default ``RunConfig``) and emits a canonical JSON
    (or CSV summary) fingerprint + metrics report for SDLC §7 identity/parity
    verification.

Units & Frames:
    SI units (m, m/s, m/s^2, rad, s). Path Frenet frame: ``s`` forward along
    the reference path, ``e_y`` / ``l`` positive to the right.

Status:
    [SIM-SURROGATE]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from adas.sim.runner import RunConfig, RunLog, run_scenario
from adas.sim.scenario import Scenario, catalogue, loc_catalogue

DEFAULT_SCENARIOS: tuple[str, ...] = (
    "LK-straight-30",
    "LK-arc-R100-50",
    "AEB-lead-stopped-50",
    "FLT-lane-dropout-short-50",
)
DEFAULT_T_END_S: float = 5.0
DEFAULT_SEED: int = 0
EXCLUDED_COLUMNS: frozenset[str] = frozenset({"wall"})
NUMERIC_SERIES_COLUMNS: tuple[str, ...] = (
    "t",
    "s",
    "e_y",
    "e_psi",
    "v",
    "delta_cmd",
    "a_cmd",
)
SCHEMA_VERSION: str = "1.0"


def _canonical_value(value: Any) -> Any:
    """Convert nested Python/NumPy values into strict JSON-serializable tokens."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval):
            return "NaN"
        if math.isinf(fval):
            return "Inf" if fval > 0 else "-Inf"
        # Normalize -0.0 to 0.0 for canonical bit representation.
        return 0.0 if fval == 0.0 else fval
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_canonical_value(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _canonical_value(v) for k, v in sorted(value.items())}
    return str(value)


def _sha256_canonical(obj: Any) -> str:
    """Return hex SHA-256 of canonical compact JSON representation."""
    payload = json.dumps(
        _canonical_value(obj),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _scenario_lookup(loc_mode: str) -> dict[str, Scenario]:
    """Build name -> Scenario index across surrogate catalogues."""
    items = list(catalogue()) + list(loc_catalogue())
    index = {sc.name: sc for sc in items}
    if loc_mode not in ("gt", "est"):
        raise ValueError(f"Unsupported loc_mode: {loc_mode!r}")
    return index


def _summarize_run(log: RunLog) -> dict[str, Any]:
    """Extract deterministic fingerprint, summary metrics, and numeric series."""
    deterministic_cols = sorted(k for k in log.rows if k not in EXCLUDED_COLUMNS)
    columns_sha256: dict[str, str] = {}
    for col_name in deterministic_cols:
        columns_sha256[col_name] = _sha256_canonical(log.rows[col_name])

    trace_sha256 = _sha256_canonical(columns_sha256)

    e_y = np.asarray(log.rows.get("e_y", []), dtype=float)
    v = np.asarray(log.rows.get("v", []), dtype=float)
    gaps = np.asarray(log.rows.get("gap", []), dtype=float)
    states = [str(s) for s in log.rows.get("state", [])]

    finite_gaps = gaps[np.isfinite(gaps)] if gaps.size > 0 else np.asarray([], dtype=float)
    min_gap_m: float | None = float(np.min(finite_gaps)) if finite_gaps.size > 0 else None

    numeric_series: dict[str, list[Any]] = {}
    for col_name in NUMERIC_SERIES_COLUMNS:
        if col_name in log.rows:
            numeric_series[col_name] = [_canonical_value(x) for x in log.rows[col_name]]

    return {
        "scenario": log.scenario,
        "seed": log.seed,
        "dt_s": log.dt,
        "ticks": len(states),
        "collided": bool(log.collided),
        "truncated": bool(log.truncated),
        "final_state": states[-1] if states else "",
        "states_visited": sorted(set(states)),
        "e_y_rms_m": float(np.sqrt(np.mean(e_y**2))) if e_y.size > 0 else 0.0,
        "e_y_max_m": float(np.max(np.abs(e_y))) if e_y.size > 0 else 0.0,
        "v_final_ms": float(v[-1]) if v.size > 0 else 0.0,
        "min_gap_m": min_gap_m,
        "columns_sha256": columns_sha256,
        "trace_sha256": trace_sha256,
        "numeric_series": numeric_series,
    }


def run_identity_baseline(
    scenarios: Sequence[str] = DEFAULT_SCENARIOS,
    seed: int = DEFAULT_SEED,
    t_end_s: float = DEFAULT_T_END_S,
    loc_mode: str = "gt",
) -> dict[str, Any]:
    """Run flags-off surrogate scenarios and return a canonical identity report."""
    index = _scenario_lookup(loc_mode)
    cfg = RunConfig(loc_mode=loc_mode)

    results: list[dict[str, Any]] = []
    for name in scenarios:
        if name not in index:
            raise ValueError(f"Unknown scenario {name!r}; available: {sorted(index)[:8]}...")
        sc = index[name]
        capped_t_end = min(sc.t_end, t_end_s) if t_end_s > 0.0 else sc.t_end
        log = run_scenario(replace(sc, t_end=capped_t_end), seed=seed, cfg=cfg)
        results.append(_summarize_run(log))

    fingerprint_sha256 = _sha256_canonical(
        [(r["scenario"], r["trace_sha256"], r["collided"], r["truncated"]) for r in results]
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "status_tag": "[SIM-SURROGATE]",
        "config": {
            "seed": seed,
            "t_end_s": t_end_s,
            "loc_mode": loc_mode,
            "flags_off": True,
            "excluded_columns": sorted(EXCLUDED_COLUMNS),
        },
        "fingerprint_sha256": fingerprint_sha256,
        "scenarios": results,
    }


def write_identity_report(report: dict[str, Any], out_path: Path, fmt: str = "auto") -> None:
    """Write an identity report as canonical JSON or CSV summary."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_fmt = out_path.suffix.lstrip(".").lower() if fmt == "auto" else fmt.lower()
    if resolved_fmt == "csv":
        fieldnames = [
            "scenario",
            "seed",
            "dt_s",
            "ticks",
            "collided",
            "truncated",
            "final_state",
            "e_y_rms_m",
            "e_y_max_m",
            "v_final_ms",
            "min_gap_m",
            "trace_sha256",
        ]
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in report["scenarios"]:
                writer.writerow({k: row[k] for k in fieldnames})
        return

    text = json.dumps(
        _canonical_value(report),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    out_path.write_text(text + "\n", encoding="utf-8")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run deterministic flags-off surrogate baseline and write identity fingerprint."
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for canonical JSON or CSV fingerprint report.",
    )
    parser.add_argument(
        "--format",
        choices=("auto", "json", "csv"),
        default="auto",
        help="Output format (default: inferred from --out extension, else json).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(DEFAULT_SCENARIOS),
        help="Scenario names from adas.sim.scenario catalogue.",
    )
    parser.add_argument(
        "--t-end",
        type=float,
        default=DEFAULT_T_END_S,
        help="Cap per-scenario simulation duration in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic PRNG seed (default: 0).",
    )
    parser.add_argument(
        "--loc-mode",
        choices=("gt", "est"),
        default="gt",
        help="Localization mode (default: gt).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = _parse_args(argv)
    report = run_identity_baseline(
        scenarios=args.scenarios,
        seed=args.seed,
        t_end_s=args.t_end,
        loc_mode=args.loc_mode,
    )
    write_identity_report(report, args.out, fmt=args.format)
    print(
        f"ident OK: {len(report['scenarios'])} scenarios, "
        f"fingerprint={report['fingerprint_sha256'][:16]} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
