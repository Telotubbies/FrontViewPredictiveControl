"""
Factory-style HMI gauge package — industrial gauges rendered with pygame.

Modules:
    theme:        HmiColors / HmiFonts / HmiTheme (created by another agent)
    speedo_gauges: HmiGaugeRenderer — speedometer, steering, pedals, MPC status,
                   CTE, heading, curvature indicators.
"""

# Lazy import — theme may not exist yet (created by another agent).
try:  # pragma: no cover - convenience re-export
    from gui.hmi.theme import HmiColors, HmiFonts, HmiTheme  # noqa: F401
except Exception:  # noqa: BLE001
    HmiColors = None  # type: ignore
    HmiFonts = None  # type: ignore
    HmiTheme = None  # type: ignore

from gui.hmi.speedo_gauges import HmiGaugeRenderer

__all__ = ["HmiGaugeRenderer", "HmiColors", "HmiFonts", "HmiTheme"]
