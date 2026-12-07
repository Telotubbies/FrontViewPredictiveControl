#!/usr/bin/env python3
"""
Standalone perception → control test.

Runs ONLY:
  1. Lane detection (DSUNet) → BEV → lane fitting → CTE/heading/curvature
  2. MPC solve with those values

No depth estimation, no ADAS, no telemetry hub, no GUI, no route planner.
Goal: isolate whether perception gives stable CTE/heading to control.

Usage:
  PYTHONPATH=$PWD:$PWD/src python scripts/test_perception_only.py --town Town04 --speed 20
"""
import argparse
import csv
import math
import os
import queue
import sys
import time

import numpy as np

# Setup paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

os.chdir(PROJECT_ROOT)


def main():
    parser = argparse.ArgumentParser(description="Perception→Control standalone test")
    parser.add_argument("--town", default="Town04")
    parser.add_argument("--speed", type=float, default=20.0, help="Target speed km/h")
    parser.add_argument("--frames", type=int, default=300, help="Max frames to run")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    import logging
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s %(message)s")

    # ── 1. Connect CARLA ──────────────────────────────────────────────────
    import carla as carla_pkg
    from core.carla_interface import CarlaInterface

    carla = CarlaInterface()
    if not carla.connect():
        print("Failed to connect to CARLA")
        return
    print(f"Connected to CARLA, loading {args.town}...")

    # Load town
    carla.world = carla.client.load_world(args.town)
    carla.blueprint_library = carla.world.get_blueprint_library()
    time.sleep(2)

    # Spawn vehicle
    carla.spawn_vehicle()
    carla.setup_camera(cam_w=640, cam_h=480, cam_fov=90)
    carla.setup_collision_sensor()

    # ── 2. Camera queue (same pattern as main.py) ─────────────────────────
    camera_queue: queue.Queue = queue.Queue(maxsize=2)

    def camera_callback(image):
        try:
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = array.reshape((480, 640, 4))
            array = array[:, :, :3]  # Drop alpha → RGB
            array = array[:, :, ::-1]  # BGR → RGB
            try:
                camera_queue.get_nowait()
                camera_queue.put_nowait(array)
            except queue.Empty:
                camera_queue.put_nowait(array)
        except Exception as e:
            print(f"Camera callback error: {e}")

    carla.camera.listen(camera_callback)

    # ── 3. Init ONLY perception pipeline ──────────────────────────────────
    from perception.lane_trajectory import LaneTrajectoryPipeline
    from perception.lane_detector import LaneDetector

    detector = LaneDetector(model_type="dsunet")
    pipeline = LaneTrajectoryPipeline(detector=detector)
    print("Perception pipeline initialized")

    # ── 4. Init ONLY MPC ──────────────────────────────────────────────────
    from control.lane_mpc import LaneMPC, MPCConfig
    from control.speed_controller import SpeedController

    mpc_cfg = MPCConfig(
        N=20, dt=0.1,
        w_cte=180.0, w_heading=90.0, w_vel=80.0,
        w_steer=60.0, w_steer_rate=400.0, w_steer_jerk=150.0,
        max_steer_rate=0.25,
    )
    mpc = LaneMPC(mpc_cfg)
    speed_ctrl = SpeedController()
    print("MPC initialized")

    # ── 5. Run loop: perception → control only ────────────────────────────
    target_speed_ms = args.speed / 3.6
    prev_steer = 0.0
    prev_throttle = 0.0
    frame_idx = 0

    # CSV log for analysis
    csv_path = "perception_control_test.csv"
    csv_file = open(csv_path, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow([
        "frame", "speed_ms", "steer", "throttle", "brake",
        "cte_m", "heading_rad", "curvature", "lane_conf",
        "geometry_valid", "mpc_solve_ms", "perception_ms",
    ])

    print(f"\nRunning {args.frames} frames, target={args.speed}km/h...")
    print("frame | speed  | steer  | cte    | heading | conf  | geom")
    print("------+--------+--------+--------+---------+-------+-----")

    try:
        while frame_idx < args.frames:
            t0 = time.time()

            # Get camera frame
            try:
                rgb = camera_queue.get(timeout=0.1)
            except queue.Empty:
                time.sleep(0.01)
                continue

            # Get vehicle state
            transform = carla.get_vehicle_transform()
            speed_ms = carla.get_vehicle_velocity()

            # ── PERCEPTION ONLY ────────────────────────────────────────────
            t_perc = time.time()
            out = pipeline.process(rgb, world=carla.world, vehicle=carla.vehicle)
            perc_ms = (time.time() - t_perc) * 1000

            cte_m = float(out.cte)
            heading = float(out.heading_err)
            curvature = float(out.curvature)
            conf = float(out.confidence)
            geom_valid = bool(out.geometry_valid)

            # ── CONTROL ONLY (MPC) ─────────────────────────────────────────
            vt = target_speed_ms

            t_mpc = time.time()
            steer_rad, accel, solver_status, mpc_traj = mpc.solve(
                x0=0, y0=cte_m, psi0=heading, v0=speed_ms,
                v_ref=vt, cte=cte_m, heading_err=heading,
                curvature=curvature, confidence=conf,
                ref_path=None,
            )
            mpc_ms = (time.time() - t_mpc) * 1000

            steer_raw = mpc.steer_to_carla(steer_rad)
            steer = 0.5 * prev_steer + 0.5 * steer_raw
            throttle, brake = speed_ctrl.compute(
                accel_mpc=accel, speed_ms=speed_ms,
                v_ref=vt, curvature=curvature, dt=0.1,
            )

            # Hard speed cap
            overshoot = speed_ms - vt
            if overshoot > 0.5:
                brake = max(brake, min(1.0, 0.3 + 0.23 * overshoot))
                throttle = 0.0

            # Apply control via carla.VehicleControl
            ctrl = carla_pkg.VehicleControl(
                throttle=float(throttle),
                steer=float(steer),
                brake=float(brake),
            )
            carla.vehicle.apply_control(ctrl)

            # Log
            writer.writerow([
                frame_idx, f"{speed_ms:.2f}", f"{steer:.4f}", f"{throttle:.3f}", f"{brake:.3f}",
                f"{cte_m:.4f}", f"{heading:.4f}", f"{curvature:.6f}", f"{conf:.4f}",
                geom_valid, f"{mpc_ms:.1f}", f"{perc_ms:.1f}",
            ])

            if frame_idx % 10 == 0:
                print(f"{frame_idx:5d} | {speed_ms*3.6:6.1f} | {steer:+.3f} | {cte_m:+.3f} | {heading:+.4f} | {conf:.3f} | {geom_valid}")

            prev_steer = steer
            prev_throttle = throttle
            frame_idx += 1

            # Maintain ~30Hz
            loop_time = time.time() - t0
            sleep_time = max(0, 1.0/30.0 - loop_time)
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        csv_file.close()
        carla.cleanup()
        print(f"\nResults saved to {csv_path}")
        print(f"Ran {frame_idx} frames")

        # Quick analysis
        if frame_idx > 10:
            import pandas as pd
            df = pd.read_csv(csv_path)
            # Skip first 15 frames (warmup)
            df = df[df["frame"] >= 15]
            if len(df) > 0:
                print("\n── Perception Stability Analysis (after warmup) ──")
                print(f"CTE:       mean={df['cte_m'].mean():+.3f}m  std={df['cte_m'].std():.3f}m  "
                      f"min={df['cte_m'].min():+.3f}  max={df['cte_m'].max():+.3f}")
                print(f"Heading:   mean={df['heading_rad'].mean():+.4f}  std={df['heading_rad'].std():.4f}")
                print(f"Curvature: mean={df['curvature'].mean():+.6f}  std={df['curvature'].std():.6f}")
                print(f"Conf:      mean={df['lane_conf'].mean():.3f}  min={df['lane_conf'].min():.3f}")
                print(f"Speed:     mean={df['speed_ms'].mean():.1f}m/s  max={df['speed_ms'].max():.1f}m/s")
                print(f"Perception: mean={df['perception_ms'].mean():.0f}ms  max={df['perception_ms'].max():.0f}ms")
                print(f"MPC:       mean={df['mpc_solve_ms'].mean():.1f}ms  max={df['mpc_solve_ms'].max():.1f}ms")

                # Check for jumps
                cte_diffs = df['cte_m'].diff().abs()
                big_jumps = cte_diffs[cte_diffs > 0.3]
                if len(big_jumps) > 0:
                    print(f"\n⚠️  CTE jumps > 0.3m: {len(big_jumps)} times")
                    print(f"   Frames: {list(big_jumps.index)}")
                    print(f"   Jumps:  {[f'{v:.3f}m' for v in big_jumps.values]}")
                else:
                    print("\n✅ No big CTE jumps (>0.3m) detected")

                heading_diffs = df['heading_rad'].diff().abs()
                big_heading = heading_diffs[heading_diffs > 0.1]
                if len(big_heading) > 0:
                    print(f"⚠️  Heading jumps > 0.1rad: {len(big_heading)} times")
                else:
                    print("✅ No big heading jumps (>0.1rad) detected")


if __name__ == "__main__":
    main()
