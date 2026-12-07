#!/usr/bin/env python3
"""Top-bar mode switcher for the ADAS RViz2 full-monitor cockpit (1920x1080).

Docks a sleek 48 px always-on-top dark bar across the top of the primary monitor
so the operator can switch between RViz2 monitor layouts in one click without
stopping `live_node.py` or CARLA. [SIM-CARLA, not validated]
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES_DIR = HERE / "modes"

MODES: tuple[tuple[str, str, str], ...] = (
    ("tesla_fsd", "TESLA FSD", "#00D4FF"),
    ("forza_racing", "FORZA RACING", "#FF4D4D"),
    ("perception_debug", "PERCEPTION DEBUG", "#F5B82E"),
    ("birdeye_nav", "BIRD'S-EYE NAV", "#2EE59D"),
)


def mode_config_path(mode_key: str) -> Path:
    """Return the .rviz layout file path for the given mode key."""
    path = MODES_DIR / f"{mode_key}.rviz"
    if not path.is_file():
        raise FileNotFoundError(f"RViz mode config not found: {path}")
    return path


def query_gpu_badge() -> str:
    """Read live GPU power draw / limit / temp for the top-bar status pill."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=1.5,
        ).strip()
        p, lim, t = [float(x.strip()) for x in out.split(",")]
        return f"GPU {p:.0f}/{lim:.0f}W  {t:.0f}°C"
    except Exception:
        return "GPU N/A"


class CockpitTopBar:
    """Borderless always-on-top mode bar that manages the active rviz2 window."""

    def __init__(self, initial_mode: str = "tesla_fsd") -> None:
        import tkinter as tk

        self.tk = tk
        self.root = tk.Tk()
        self.root.title("ADAS Cockpit Mode Bar")
        self.root.configure(bg="#0D1117")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)

        sw = self.root.winfo_screenwidth()
        self.root.geometry(f"{sw}x48+0+0")

        self.active_mode: str = initial_mode
        self.rviz_proc: subprocess.Popen | None = None
        self.buttons: dict[str, tk.Button] = {}

        # Left brand badge
        tk.Label(
            self.root,
            text="  ADAS COCKPIT",
            bg="#0D1117",
            fg="#00D4FF",
            font=("DejaVu Sans", 11, "bold"),
        ).pack(side=tk.LEFT, padx=(8, 16))

        # Mode switcher buttons
        for key, label, accent in MODES:
            btn = tk.Button(
                self.root,
                text=label,
                command=lambda k=key: self.switch_mode(k),
                bg="#161B22",
                fg="#C9D1D9",
                activebackground="#21262D",
                activeforeground="#FFFFFF",
                relief=tk.FLAT,
                bd=0,
                padx=16,
                pady=6,
                font=("DejaVu Sans", 10, "bold"),
                cursor="hand2",
            )
            btn.pack(side=tk.LEFT, padx=4, pady=6)
            self.buttons[key] = btn

        # Right close button
        tk.Button(
            self.root,
            text="EXIT",
            command=self.close_all,
            bg="#3B1A1E",
            fg="#FF7B72",
            activebackground="#5A2229",
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            padx=14,
            pady=6,
            font=("DejaVu Sans", 9, "bold"),
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(8, 12), pady=6)

        # Live GPU power/temp pill
        self.gpu_var = tk.StringVar(value=query_gpu_badge())
        tk.Label(
            self.root,
            textvariable=self.gpu_var,
            bg="#161B22",
            fg="#58D68D",
            padx=12,
            pady=5,
            font=("DejaVu Sans Mono", 9, "bold"),
        ).pack(side=tk.RIGHT, padx=6, pady=6)

        # Active mode status pill
        self.status_var = tk.StringVar(value="")
        tk.Label(
            self.root,
            textvariable=self.status_var,
            bg="#0D1117",
            fg="#8B949E",
            font=("DejaVu Sans", 9),
        ).pack(side=tk.RIGHT, padx=10)

        self.root.protocol("WM_DELETE_WINDOW", self.close_all)
        self.switch_mode(initial_mode)
        self._poll_gpu()

    def _poll_gpu(self) -> None:
        self.gpu_var.set(query_gpu_badge())
        self.root.after(2000, self._poll_gpu)

    def _stop_rviz(self) -> None:
        if self.rviz_proc is not None and self.rviz_proc.poll() is None:
            self.rviz_proc.terminate()
            try:
                self.rviz_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.rviz_proc.kill()
        self.rviz_proc = None

    def switch_mode(self, mode_key: str) -> None:
        cfg = mode_config_path(mode_key)
        self.active_mode = mode_key
        for key, _label, accent in MODES:
            b = self.buttons[key]
            if key == mode_key:
                b.configure(bg=accent, fg="#0D1117")
            else:
                b.configure(bg="#161B22", fg="#C9D1D9")
        self.status_var.set(f"Layout: {cfg.name}")
        self._stop_rviz()

        env = os.environ.copy()
        env.setdefault("DISPLAY", ":0")
        env["ROS_DOMAIN_ID"] = "42"
        env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
        env["FASTDDS_BUILTIN_TRANSPORTS"] = "UDPv4"
        cmd = f"source /opt/ros/jazzy/setup.bash && exec rviz2 -d '{cfg}'"
        self.rviz_proc = subprocess.Popen(
            ["bash", "-c", cmd],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def close_all(self) -> None:
        self._stop_rviz()
        self.root.destroy()

    def run(self) -> None:
        signal.signal(signal.SIGINT, lambda *_: self.close_all())
        signal.signal(signal.SIGTERM, lambda *_: self.close_all())
        self.root.mainloop()


def main(argv: list[str] | None = None) -> int:
    mode = argv[0] if argv else "tesla_fsd"
    CockpitTopBar(initial_mode=mode).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
