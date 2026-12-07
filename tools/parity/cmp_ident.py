"""Compare two surrogate identity/parity baselines produced by ``ident.py``.

Purpose:
    Enforces SDLC §7 identity/parity gates:
      - Exact bit-identical verification (default, ``--tol`` omitted) for
        flags-off Python refactors and opt-in feature additions.
      - Tolerance-bounded numerical parity (``--tol <eps>``) for native
        C++/Rust port verification against the Python reference.

Units & Frames:
    Comparisons operate on SI numeric series and canonical SHA-256 digests
    emitted by ``tools/parity/ident.py``.

Status:
    [SIM-SURROGATE]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

SUMMARY_NUMERIC_FIELDS: tuple[str, ...] = (
    "e_y_rms_m",
    "e_y_max_m",
    "v_final_ms",
    "min_gap_m",
)
DISCRETE_FIELDS: tuple[str, ...] = (
    "seed",
    "dt_s",
    "ticks",
    "collided",
    "truncated",
    "final_state",
    "states_visited",
)


def _to_float(val: Any) -> float | None:
    """Decode canonical JSON float tokens (including 'NaN', 'Inf', '-Inf')."""
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        if val == "NaN":
            return math.nan
        if val == "Inf":
            return math.inf
        if val == "-Inf":
            return -math.inf
        return float(val)
    raise TypeError(f"Cannot convert {val!r} to float")


def _floats_within(a: Any, b: Any, tol: float) -> tuple[bool, float]:
    """Return (match, abs_diff) for two canonical numeric values."""
    fa, fb = _to_float(a), _to_float(b)
    if fa is None and fb is None:
        return True, 0.0
    if fa is None or fb is None:
        return False, math.inf
    if math.isnan(fa) and math.isnan(fb):
        return True, 0.0
    if math.isnan(fa) or math.isnan(fb):
        return False, math.inf
    if fa == fb:
        return True, 0.0
    diff = abs(fa - fb)
    return diff <= tol, diff


def _load_report(path: Path) -> dict[str, Any]:
    """Load a JSON or CSV report produced by ``tools/parity/ident.py``."""
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        scenarios = []
        for row in rows:
            scenarios.append(
                {
                    "scenario": row["scenario"],
                    "seed": int(row["seed"]),
                    "dt_s": float(row["dt_s"]),
                    "ticks": int(row["ticks"]),
                    "collided": row["collided"] == "True",
                    "truncated": row["truncated"] == "True",
                    "final_state": row["final_state"],
                    "states_visited": [],
                    "e_y_rms_m": float(row["e_y_rms_m"]),
                    "e_y_max_m": float(row["e_y_max_m"]),
                    "v_final_ms": float(row["v_final_ms"]),
                    "min_gap_m": _to_float(row["min_gap_m"]),
                    "columns_sha256": {},
                    "trace_sha256": row["trace_sha256"],
                    "numeric_series": {},
                }
            )
        return {"schema_version": "csv", "fingerprint_sha256": "", "scenarios": scenarios}

    return json.loads(path.read_text(encoding="utf-8"))


def _compare_series(
    scenario: str,
    base_series: dict[str, list[Any]],
    cand_series: dict[str, list[Any]],
    tol: float,
) -> tuple[list[str], float]:
    """Compare numeric series element-wise within tolerance."""
    diffs: list[str] = []
    max_abs_diff = 0.0
    all_keys = sorted(set(base_series) | set(cand_series))
    for col in all_keys:
        if col not in base_series or col not in cand_series:
            diffs.append(f"[{scenario}] missing numeric_series column: {col}")
            continue
        b_vals, c_vals = base_series[col], cand_series[col]
        if len(b_vals) != len(c_vals):
            diffs.append(
                f"[{scenario}] series {col!r} length mismatch: "
                f"base={len(b_vals)} vs cand={len(c_vals)}"
            )
            continue
        first_bad: tuple[int, Any, Any, float] | None = None
        col_max = 0.0
        for idx, (bv, cv) in enumerate(zip(b_vals, c_vals)):
            ok, delta = _floats_within(bv, cv, tol)
            if math.isfinite(delta):
                col_max = max(col_max, delta)
                max_abs_diff = max(max_abs_diff, delta)
            if not ok and first_bad is None:
                first_bad = (idx, bv, cv, delta)
        if first_bad is not None:
            idx, bv, cv, delta = first_bad
            diffs.append(
                f"[{scenario}] series {col!r} diverged at tick {idx}: "
                f"base={bv!r} vs cand={cv!r} (|diff|={delta:.3e}, max={col_max:.3e}, tol={tol:.3e})"
            )
    return diffs, max_abs_diff


def compare_reports(
    base: dict[str, Any],
    cand: dict[str, Any],
    tol: float | None = None,
) -> tuple[bool, list[str]]:
    """Compare two identity reports.

    Returns:
        ``(matched, messages)`` where ``messages`` describes any mismatches
        (or a concise pass summary when matched).
    """
    diffs: list[str] = []
    base_list = base.get("scenarios", [])
    cand_list = cand.get("scenarios", [])

    base_names = [s["scenario"] for s in base_list]
    cand_names = [s["scenario"] for s in cand_list]
    if base_names != cand_names:
        diffs.append(f"Scenario list mismatch: base={base_names} vs cand={cand_names}")
        return False, diffs

    exact = tol is None
    eff_tol = 0.0 if exact else float(tol)
    if eff_tol < 0.0:
        raise ValueError(f"--tol must be >= 0, got {eff_tol}")

    overall_max_diff = 0.0

    if exact and base.get("fingerprint_sha256") != cand.get("fingerprint_sha256"):
        diffs.append(
            f"Top-level fingerprint mismatch: "
            f"base={base.get('fingerprint_sha256')} vs cand={cand.get('fingerprint_sha256')}"
        )

    for b_sc, c_sc in zip(base_list, cand_list):
        name = b_sc["scenario"]
        for field in DISCRETE_FIELDS:
            if b_sc.get(field) != c_sc.get(field):
                diffs.append(
                    f"[{name}] field {field!r} mismatch: "
                    f"base={b_sc.get(field)!r} vs cand={c_sc.get(field)!r}"
                )

        if exact:
            if b_sc.get("trace_sha256") != c_sc.get("trace_sha256"):
                diffs.append(
                    f"[{name}] trace_sha256 mismatch: "
                    f"base={b_sc.get('trace_sha256')} vs cand={c_sc.get('trace_sha256')}"
                )
            b_cols = b_sc.get("columns_sha256", {})
            c_cols = c_sc.get("columns_sha256", {})
            for col in sorted(set(b_cols) | set(c_cols)):
                if b_cols.get(col) != c_cols.get(col):
                    diffs.append(
                        f"[{name}] column {col!r} digest mismatch: "
                        f"base={str(b_cols.get(col))[:12]} vs cand={str(c_cols.get(col))[:12]}"
                    )

        for field in SUMMARY_NUMERIC_FIELDS:
            ok, delta = _floats_within(b_sc.get(field), c_sc.get(field), eff_tol)
            if math.isfinite(delta):
                overall_max_diff = max(overall_max_diff, delta)
            if not ok:
                diffs.append(
                    f"[{name}] metric {field!r} mismatch: "
                    f"base={b_sc.get(field)!r} vs cand={c_sc.get(field)!r} "
                    f"(|diff|={delta:.3e}, tol={eff_tol:.3e})"
                )

        s_diffs, s_max = _compare_series(
            name,
            b_sc.get("numeric_series", {}),
            c_sc.get("numeric_series", {}),
            eff_tol,
        )
        overall_max_diff = max(overall_max_diff, s_max)
        diffs.extend(s_diffs)

    if diffs:
        return False, diffs

    mode = "exact bit-identical" if exact else f"within tol={eff_tol:.3e}"
    summary = (
        f"PARITY OK ({mode}): {len(base_list)} scenarios matched "
        f"(max |diff|={overall_max_diff:.3e})"
    )
    return True, [summary]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two identity/parity outputs generated by tools/parity/ident.py."
    )
    parser.add_argument("--base", type=Path, required=True, help="Baseline report path.")
    parser.add_argument("--cand", type=Path, required=True, help="Candidate report path.")
    parser.add_argument(
        "--tol",
        type=float,
        default=None,
        help="Optional absolute numeric tolerance for native C++/Rust parity (default: exact).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Exits 0 on match, 1 on mismatch."""
    args = _parse_args(argv)
    base = _load_report(args.base)
    cand = _load_report(args.cand)
    matched, messages = compare_reports(base, cand, tol=args.tol)
    stream = sys.stdout if matched else sys.stderr
    for line in messages:
        print(line, file=stream)
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
