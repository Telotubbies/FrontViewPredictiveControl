#!/usr/bin/env python3
"""Benchmark GPU latency, throughput, and real power draw for FrontViewPredictiveControl."""
import subprocess
import threading
import time
import statistics
import torch
import torch.nn as nn


def sample_gpu(stop_event: threading.Event, samples: list):
    while not stop_event.is_set():
        out = subprocess.check_output(
            [
                "nvidia-smi", "-i", "0",
                "--query-gpu=power.draw,power.limit,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        parts = [float(x.strip()) for x in out.split(",")]
        samples.append(parts)
        time.sleep(0.2)


def main():
    assert torch.cuda.is_available(), "CUDA not available"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    dev = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    # Perception-like FP16 workload: 640x352 RGB conv stack (similar to LaneSeg U-Net / YOLO backbone)
    net = nn.Sequential(
        nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(256, 128, 2, stride=2), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(128, 64, 2, stride=2), nn.ReLU(inplace=True),
        nn.Conv2d(64, 1, 1),
    ).to(dev).eval()

    x = torch.randn(4, 3, 352, 640, device=dev)  # batch=4 sustained load
    a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.float16)

    # Warmup
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(20):
            _ = net(x)
            _ = a @ b
    torch.cuda.synchronize()

    samples = []
    stop = threading.Event()
    t = threading.Thread(target=sample_gpu, args=(stop, samples), daemon=True)
    t.start()

    lat_ms = []
    t_start = time.perf_counter()
    iters = 150
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(iters):
            t0 = time.perf_counter()
            y = net(x)
            c = a @ b
            torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1e3)
            if torch.isnan(y).any() or torch.isnan(c).any():
                raise RuntimeError("NaN detected! Undervolt offset may be too aggressive.")
    elapsed = time.perf_counter() - t_start
    stop.set()
    t.join()

    lat_ms.sort()
    p50 = lat_ms[int(0.50 * len(lat_ms))]
    p99 = lat_ms[int(0.99 * len(lat_ms))]
    pwrs = [s[0] for s in samples]
    pl = samples[-1][1] if samples else 0
    clks = [s[2] for s in samples]
    temps = [s[4] for s in samples]
    utils = [s[5] for s in samples]

    print(f"\n=== Benchmark Result ({iters} iters in {elapsed:.2f}s) ===")
    print(f"Stability : PASS (0 NaN / 0 CUDA errors)")
    print(f"Latency   : p50 = {p50:.2f} ms | p99 = {p99:.2f} ms | Throughput = {iters / elapsed:.1f} iter/s")
    print(f"Power     : avg = {statistics.mean(pwrs):.1f} W | peak = {max(pwrs):.1f} W (Limit: {pl:.0f} W)")
    print(f"Core Clock: avg = {statistics.mean(clks):.0f} MHz | peak = {max(clks):.0f} MHz")
    print(f"Temp/Util : peak = {max(temps):.0f} C | avg GPU util = {statistics.mean(utils):.0f}%")


if __name__ == "__main__":
    main()
