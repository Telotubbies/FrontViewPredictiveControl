"""Digital twin RViz2 panels drawn with Pillow only (no ROS, no adas imports): CAN/ECU & Perception."""
from typing import Any, Mapping

from PIL import Image

import panels

DEFAULT_SIZE = (460, 260)
CARD_BG, CARD_BORDER, SUB_BG = (24, 28, 36), (46, 53, 66), (19, 22, 29)
CYAN = (56, 189, 248)
LAMP_RGB = {"RED": panels.RED, "YELLOW": panels.AMBER, "GREEN": panels.GREEN}


def _fmt_int(v: Any) -> str:
    return str(int(v)) if panels._num(v) else "-"


def _fmt_flt(v: Any, decimals: int = 1, unit: str = "") -> str:
    if not panels._num(v):
        return "-"
    s = f"{float(v):.{decimals}f}"
    return f"{s} {unit}".strip()


def _fmt_pct(v: Any) -> str:
    return f"{float(v) * 100:.0f}%" if panels._num(v) else "-"


def _can_status(can: Any, shield: Any) -> tuple[str, tuple[int, int, int]]:
    has_can = isinstance(can, Mapping) and bool(can)
    has_sh = isinstance(shield, Mapping) and bool(shield)
    if not has_can and not has_sh:
        return "NO DATA", panels.MUTED
    if (has_sh and shield.get("mrm_required")) or (has_can and can.get("healthy") is False):
        return ("FAULT · MRM" if (has_sh and shield.get("mrm_required")) else "FAULT"), panels.RED
    if has_sh and shield.get("intervened"):
        return "INTERVENED", panels.AMBER
    return "HEALTHY", panels.GREEN


def _draw_card(c: panels._Canvas, w: int, h: int, accent: tuple[int, int, int]) -> None:
    c.d.rounded_rectangle((8, 8, w - 8, h - 8), radius=10, fill=CARD_BG, outline=CARD_BORDER, width=1)
    c.d.rounded_rectangle((8, 16, 12, h - 16), radius=2, fill=accent)


def _draw_pill(c: panels._Canvas, x_right: int, y: int, label: str,
               bg: tuple[int, int, int], fg: tuple[int, int, int]) -> None:
    f = panels.font(12, True)
    pw = int(f.getlength(label)) + 20
    x0 = max(16, x_right - pw)
    c.d.rounded_rectangle((x0, y, x_right, y + 22), radius=11, fill=bg)
    c.text(x_right - 10, y + 4, label, 12, fg, True, right=True, maxw=pw - 12)


def _draw_bar(c: panels._Canvas, x0: int, y0: int, bw: int, frac: Any,
              col: tuple[int, int, int]) -> None:
    c.d.rounded_rectangle((x0, y0, x0 + bw, y0 + 6), radius=3, fill=CARD_BORDER)
    if panels._num(frac):
        fill_w = max(4, int(bw * max(0.0, min(1.0, float(frac)))))
        c.d.rounded_rectangle((x0, y0, x0 + fill_w, y0 + 6), radius=3, fill=col)


def _draw_can_kpis(c: panels._Canvas, can: Any, w: int) -> None:
    c.d.rounded_rectangle((20, 46, w - 18, 134), radius=8, fill=SUB_BG, outline=CARD_BORDER, width=1)
    if not isinstance(can, Mapping) or not can:
        c.text(32, 80, "CAN BUS: no data", 15, panels.MUTED)
        return
    cw = (w - 50) // 3
    load = can.get("bus_load_pct")
    load_col = (panels.RED if panels._num(load) and load >= 80 else
                panels.AMBER if panels._num(load) and load >= 50 else panels.GREEN)
    c.text(28, 54, "BUS LOAD", 11, panels.MUTED, True, maxw=cw)
    c.text(28, 70, _fmt_flt(load, 1, "%"), 22, panels.TEXT, True, maxw=cw)
    _draw_bar(c, 28, 108, cw - 12, load / 100.0 if panels._num(load) else None, load_col)

    x1 = 28 + cw
    c.text(x1, 54, "LATENCY", 11, panels.MUTED, True, maxw=cw)
    c.text(x1, 70, _fmt_flt(can.get("latency_ms"), 1, "ms"), 22, panels.TEXT, True, maxw=cw)

    x2 = 28 + 2 * cw
    errs = [can.get(k) for k in ("drop_count", "crc_err_count", "stale_count")]
    err_sum = sum(int(v) for v in errs) if all(panels._num(v) for v in errs) else None
    err_col = panels.GREEN if err_sum == 0 else panels.RED if err_sum is not None else panels.MUTED
    dtc = f"DTC 0x{int(can['dtc_mask']):02X}" if panels._num(can.get("dtc_mask")) else "DTC -"
    c.text(x2, 54, "ERRORS", 11, panels.MUTED, True, maxw=cw)
    c.text(x2, 70, "-" if err_sum is None else str(err_sum), 22, err_col, True, maxw=cw)
    c.text(x2, 104, dtc, 12, panels.MUTED, True, maxw=cw)


def _draw_shield_footer(c: panels._Canvas, shield: Any, can: Any, w: int, h: int) -> None:
    c.d.rounded_rectangle((20, 142, w - 18, h - 16), radius=8, fill=SUB_BG, outline=CARD_BORDER, width=1)
    alive = f"Alive #{_fmt_int(can.get('alive_cnt'))}" if isinstance(can, Mapping) and can else ""
    if not isinstance(shield, Mapping) or not shield:
        c.text(30, 174, "SAFETY SHIELD: no data", 15, panels.MUTED, maxw=w - 150)
        if alive:
            c.text(w - 28, 176, alive, 12, panels.MUTED, True, right=True)
        return
    mrm, itv = bool(shield.get("mrm_required")), bool(shield.get("intervened"))
    chip, col = (("MRM TRIGGERED", panels.RED) if mrm else
                 ("SHIELD ACTIVE", panels.AMBER) if itv else ("PASS-THROUGH", panels.GREEN))
    _draw_pill(c, min(w - 120, 165), 152, chip, col, panels.BG)
    if alive:
        c.text(w - 28, 156, alive, 12, panels.MUTED, True, right=True)
    reason = str(shield.get("reason") or "-")
    c.text(30, 186, f"Reason: {reason}", 13, panels.TEXT if reason != "-" else panels.MUTED, maxw=w - 60)


def draw_can_ecu(header: Mapping[str, Any], size: tuple[int, int] = DEFAULT_SIZE) -> Image.Image:
    """Render CAN-FD health KPI strip and safety shield status panel."""
    c = panels._Canvas(size)
    w, h = size
    can = header.get("can") if isinstance(header, Mapping) else None
    shield = header.get("shield") if isinstance(header, Mapping) else None
    status, accent = _can_status(can, shield)
    _draw_card(c, w, h, accent)
    c.text(22, 16, "CAN-FD & ECU", 16, panels.TEXT, True, maxw=w - 160)
    _draw_pill(c, w - 18, 14, status, accent, panels.BG)
    _draw_can_kpis(c, can, w)
    _draw_shield_footer(c, shield, can, w, h)
    return c.im


def _draw_cmp_box(c: panels._Canvas, box: tuple[int, int, int, int], title: str,
                  accent: tuple[int, int, int], count: str, vru: str, light: str) -> None:
    x0, y0, x1, y1 = box
    c.d.rounded_rectangle(box, radius=8, fill=SUB_BG, outline=CARD_BORDER, width=1)
    c.d.rounded_rectangle((x0, y0 + 8, x0 + 3, y1 - 8), radius=1, fill=accent)
    c.text(x0 + 12, y0 + 8, title, 11, accent, True, maxw=x1 - x0 - 20)
    if count is None:
        c.text(x0 + 12, y0 + 42, "NO DATA", 15, panels.MUTED)
        return
    c.text(x0 + 12, y0 + 28, count, 24, panels.TEXT, True, maxw=70)
    c.text(x0 + 54, y0 + 38, "objects", 12, panels.MUTED, maxw=x1 - x0 - 62)
    c.text(x0 + 12, y0 + 66, f"VRU {vru}", 12, panels.TEXT, True, maxw=75)
    lx = x0 + 96
    lamp_col = LAMP_RGB.get(light.upper(), panels.DIM_LAMP)
    c.d.ellipse((lx, y0 + 68, lx + 10, y0 + 78), fill=lamp_col, outline=CARD_BORDER)
    c.text(lx + 15, y0 + 66, light, 12, panels.TEXT if light != "-" else panels.MUTED,
           True, maxw=x1 - lx - 20)


def _draw_shadow_footer(c: panels._Canvas, shadow: Any, w: int, h: int) -> None:
    c.d.rounded_rectangle((20, 152, w - 18, h - 16), radius=8, fill=SUB_BG, outline=CARD_BORDER, width=1)
    if not isinstance(shadow, Mapping) or not shadow:
        c.text(30, 184, "Shadow quality: NO DATA", 15, panels.MUTED)
        return
    rec, prec = shadow.get("recall"), shadow.get("precision")
    rec_col = (panels.GREEN if panels._num(rec) and rec >= 0.8 else
               panels.AMBER if panels._num(rec) and rec >= 0.5 else panels.RED)
    c.text(30, 160, "RECALL", 11, panels.MUTED, True)
    c.text(30, 174, _fmt_pct(rec), 18, panels.TEXT, True, maxw=80)
    _draw_bar(c, 92, 182, 80, rec, rec_col)
    c.text(192, 160, "PRECISION", 11, panels.MUTED, True)
    c.text(192, 174, _fmt_pct(prec), 18, panels.TEXT, True, maxw=90)
    c.text(300, 160, "POS RMSE", 11, panels.MUTED, True)
    c.text(300, 174, _fmt_flt(shadow.get("pos_rmse_m"), 2, "m"), 18, panels.TEXT, True, maxw=120)

    chips = [("TP", _fmt_int(shadow.get("tp")), panels.GREEN),
             ("FP", _fmt_int(shadow.get("fp")), panels.AMBER),
             ("FN", _fmt_int(shadow.get("fn")), panels.RED)]
    for i, (lbl, val, col) in enumerate(chips):
        cx = 30 + i * 130
        c.text(cx, 206, f"{lbl}  {val}", 13, col, True, maxw=110)


def draw_perception_cmp(header: Mapping[str, Any], size: tuple[int, int] = DEFAULT_SIZE) -> Image.Image:
    """Render AI perception vs simulator truth comparison and shadow quality panel."""
    c = panels._Canvas(size)
    w, h = size
    ai = header.get("ai_perception") if isinstance(header, Mapping) else None
    objs = header.get("objects") if isinstance(header, Mapping) else None
    sig = header.get("signal") if isinstance(header, Mapping) else None
    has_ai = isinstance(ai, Mapping) and bool(ai) and ai.get("backend") != "off"
    _draw_card(c, w, h, CYAN if has_ai else panels.MUTED)
    c.text(22, 16, "AI PERCEPTION", 16, panels.TEXT, True, maxw=w - 190)

    if has_ai:
        pill = f"{ai.get('backend') or '-'} · {_fmt_flt(ai.get('latency_ms'), 1, 'ms')}"
        _draw_pill(c, w - 18, 14, pill, CARD_BORDER, panels.TEXT)
    else:
        _draw_pill(c, w - 18, 14, "NO DATA", panels.MUTED, panels.BG)

    mid = w // 2
    ai_args = ((_fmt_int(ai.get("objects_count")), _fmt_int(ai.get("vru_count")),
                str(ai.get("light_color") or "-")) if has_ai else (None, "-", "-"))
    _draw_cmp_box(c, (20, 46, mid - 5, 142), "AI MODEL", CYAN, *ai_args)

    if isinstance(objs, (list, tuple)):
        vru_n = sum(1 for o in objs if isinstance(o, Mapping) and o.get("vru"))
        sig_col = str(sig.get("color") or "-") if isinstance(sig, Mapping) else "-"
        tr_args = (str(len(objs)), str(vru_n), sig_col)
    else:
        tr_args = (None, "-", "-")
    _draw_cmp_box(c, (mid + 5, 46, w - 18, 142), "SIMULATOR TRUTH", panels.AMBER, *tr_args)
    _draw_shadow_footer(c, ai.get("shadow") if has_ai else None, w, h)
    return c.im
