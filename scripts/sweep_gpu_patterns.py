#!/usr/bin/env python3
"""Sweep multiple RTX 3080 Ti power/undervolt/clock patterns and rank by perf & perf/watt."""
import ctypes
import statistics
import subprocess
import sys
import threading
import time
import torch
import torch.nn as nn

PATTERNS = [
    # (name, pl_w, core_off_mhz, max_clk_mhz_or_0_unlocked, mem_off_mhz)
    ("P1_150W_PL_only",        150,   0,    0,   0),
    ("P2_150W_UV150_1455",     150, 150, 1455,   0),
    ("P3_180W_PL_only",        180,   0,    0,   0),
    ("P4_180W_UV165_1575",     180, 165, 1575,   0),
    ("P5_180W_UV180_1680",     180, 180, 1680,   0),
    ("P6_180W_UV180_1680_M500",180, 180, 1680, 500),
    ("P7_200W_UV165_1740",     200, 165, 1740,   0),
    ("P8_200W_UV180_1800_M500",200, 180, 1800, 500),
]

NVML = ctypes.CDLL("libnvidia-ml.so.1")


def apply_pattern(pl: int, core_off: int, max_clk: int, mem_off: int):
    subprocess.run(["nvidia-smi", "-i", "0", "-pm", "1"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["nvidia-smi", "-i", "0", "-pl", str(pl)], check=True, stdout=subprocess.DEVNULL)
    if max_clk > 0:
        subprocess.run(["nvidia-smi", "-i", "0", "-lgc", f"210,{max_clk}"], check=True, stdout=subprocess.DEVNULL)
    else:
        subprocess.run(["nvidia-smi", "-i", "0", "-rgc"], check=True, stdout=subprocess.DEVNULL)

    NVML.nvmlInit_v2()
    try:
        h = ctypes.c_void_p()
        NVML.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))
        rc1 = NVML.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int(core_off))
        rc2 = 0
        if hasattr(NVML, "nvmlDeviceSetMemClkVfOffset"):
            rc2 = NVML.nvmlDeviceSetMemClkVfOffset(h, ctypes.c_int(mem_off))
        if rc1 != 0:
            raise RuntimeError(f"SetGpcClkVfOffset({core_off}) failed rc={rc1}")
        return rc2 == 0
    finally:
        NVML.nvmlShutdown()


def sample_gpu(stop_event: threading.Event, samples: list):
    while not stop_event.is_set():
        out = subprocess.check_output(
            [
                "nvidia-smi", "-i", "0",
                "--query-gpu=power.draw,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        samples.append([float(x.strip()) for x in out.split(",")])
        time.sleep(0.15)


def run_bench(net, x, a, b, iters=300):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(30):
            _ = net(x)
            _ = a @ b
    torch.cuda.synchronize()

    samples = []
    stop = threading.Event()
    t = threading.Thread(target=sample_gpu, args=(stop, samples), daemon=True)
    t.start()

    lat = []
    t_start = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(iters):
            t0 = time.perf_counter()
            y = net(x)
            c = a @ b
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1e3)
            if torch.isnan(y).any() or torch.isnan(c).any():
                stop.set()
                t.join()
                return None
    elapsed = time.perf_counter() - t_start
    stop.set()
    t.join()

    lat.sort()
    pwrs = [s[0] for s in samples]
    clks = [s[1] for s in samples]
    mclks = [s[2] for s in samples]
    temps = [s[3] for s in samples]
    ips = iters / elapsed
    avg_w = statistics.mean(pwrs)
    peak_w = max(pwrs)
    return {
        "ips": ips,
        "p50": lat[int(0.50 * len(lat))],
        "p99": lat[int(0.99 * len(lat))],
        "avg_w": avg_w,
        "peak_w": peak_w,
        "eff_avg": ips / avg_w,
        "eff_peak": ips / peak_w,
        "avg_clk": statistics.mean(clks),
        "mem_clk": statistics.mean(mclks),
        "peak_temp": max(temps),
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda:0")

    net = nn.Sequential(
        nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(256, 128, 2, stride=2), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(128, 64, 2, stride=2), nn.ReLU(inplace=True),
        nn.Conv2d(64, 1, 1),
    ).to(dev).eval()

    x = torch.randn(4, 3, 352, 640, device=dev)
    a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.float16)

    print(f"{'Pattern':<25} | {'iter/s':>6} | {'p50ms':>5} | {'p99ms':>5} | {'AvgW':>5} | {'PeakW':>5} | {'Perf/W':>6} | {'Clk':>4} | {'Temp':>4}")
    print("-" * 92)

    results = []
    for name, pl, coff, mclk, moff in PATTERNS:
        try:
            apply_pattern(pl, coff, mclk, moff)
            time.sleep(0.6)
            r = run_bench(net, x, a, b, iters=300)
            if r is None:
                print(f"{name:<25} | FAILED (NaN)")
                continue
            results.append((name, pl, coff, mclk, moff, r))
            print(
                f"{name:<25} | {r['ips']:6.1f} | {r['p50']:5.2f} | {r['p99']:5.2f} | "
                f"{r['avg_w']:5.1f} | {r['peak_w']:5.1f} | {r['eff_avg']:6.3f} | "
                f"{r['avg_clk']:4.0f} | {r['peak_temp']:3.0f}C"
            )
        except Exception as e:
            print(f"{name:<25} | ERROR: {e}")

    if results:
        best_eff = max(results, key=lambda t: t[5]["eff_avg"])
        best_perf = max(results, key=lambda t: t[5]["ips"])
        print("\nBest Efficiency (Perf/W):", best_eff[0], f"({best_eff[5]['ips']:.1f} iter/s @ {best_eff[5]['avg_w']:.1f}W avg, {best_eff[5]['peak_w']:.1f}W peak)")
        print("Best Performance (<=200W):", best_perf[0], f"({best_perf[5]['ips']:.1f} iter/s @ {best_perf[5]['avg_w']:.1f}W avg, {best_perf[5]['peak_w']:.1f}W peak)")


if __name__ == "__main__":
    main()
