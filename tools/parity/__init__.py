"""Deterministic identity and parity verification tools for the ADAS stack.

Purpose:
    Provides CLI and library entry points to capture deterministic flags-off
    surrogate simulation fingerprints (``ident.py``) and compare baseline vs.
    candidate runs for bit-identical Python identity or tolerance-bounded
    native C++/Rust parity (``cmp_ident.py``) per ``docs/process/SDLC.md`` §7.

Units & Frames:
    SI units (m, m/s, m/s^2, rad, s). Path Frenet frame: ``s`` forward along
    the reference path, ``e_y`` / ``l`` positive to the right.

Status:
    [SIM-SURROGATE]
"""

from __future__ import annotations

__all__ = ["ident", "cmp_ident"]
