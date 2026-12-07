#!/usr/bin/env python3
"""
Test เล็ก: spawn รถที่หลายจุด → perception + MPC trajectory
ตีเส้น MPC trajectory ลงบนภาพ ดูว่าตรงกับเลน (dash) ไหม

ใช้ projection เดียวกับ pipeline (_ground_to_image) เพื่อความถูกต้อง

Usage:
  PYTHONPATH=$PWD:$PWD/src python scripts/test_mpc_trajectory.py --town Town04 --spawns 0,5,10,20
"""
import argparse
import math
import os
import queue
import sys
import time

import numpy as np
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
os.chdir(PROJECT_ROOT)


def ground_to_image_batch(pipeline, x_m, y_m):
    """Project vehicle-frame ground points (x_forward, y_lateral) to image (row, col).
    Uses the pipeline's camera model (pitch, height, focal length)."""
    rows, cols = pipeline._ground_to_image(
        np.asarray(x_m, dtype=np.float64),
        np.asarray(y_m, dtype=np.float64),
    )
    return rows, cols


def run_one_spawn(carla, spawn_idx, spawn_points, pipeline, mpc, speed, save_path):
    """Run perception + MPC at one spawn point, save visualization."""
    sp = spawn_points[spawn_idx]
    print(f"\n── Spawn {spawn_idx}: ({sp.location.x:.1f}, {sp.location.y:.1f}) yaw={sp.rotation.yaw:.1f}° ──")

    # Spawn vehicle
    carla.spawn_vehicle(spawn_point=sp)
    carla.setup_camera(cam_w=640, cam_h=480, cam_fov=90)

    # Camera queue
    camera_queue: queue.Queue = queue.Queue(maxsize=2)
    def camera_callback(image):
        try:
            arr = np.frombuffer(image.raw_data, dtype=np.uint8)
            arr = arr.reshape((480, 640, 4))[:, :, :3][:, :, ::-1]
            try:
                camera_queue.get_nowait()
                camera_queue.put_nowait(arr)
            except queue.Empty:
                camera_queue.put_nowait(arr)
        except Exception:
            pass
    carla.camera.listen(camera_callback)

    # Wait for frame
    rgb = None
    for _ in range(60):
        try:
            rgb = camera_queue.get(timeout=0.5)
            break
        except queue.Empty:
            time.sleep(0.1)
    if rgb is None:
        print("  No camera frame!")
        carla.cleanup()
        return None

    # Perception
    out = pipeline.process(rgb, world=carla.world, vehicle=carla.vehicle)
    cte_m = float(out.cte)
    heading = float(out.heading_err)
    curvature = float(out.curvature)
    conf = float(out.confidence)
    geom_valid = bool(out.geometry_valid)

    # MPC
    steer_rad, accel, status, mpc_traj = mpc.solve(
        x0=0, y0=cte_m, psi0=heading, v0=speed,
        v_ref=speed, cte=cte_m, heading_err=heading,
        curvature=curvature, confidence=conf,
        ref_path=None,
    )
    steer_carla = mpc.steer_to_carla(steer_rad)

    print(f"  CTE={cte_m:+.3f}m  head={heading:+.4f}  conf={conf:.3f}  "
          f"steer={steer_carla:+.4f}  status={status}")

    # ── Draw ──────────────────────────────────────────────────────────────
    vis = rgb.copy()
    # Resize to pipeline's cam_w/cam_h for consistent projection
    cam_w = pipeline.cam_w
    cam_h = pipeline.cam_h
    vis = cv2.resize(vis, (cam_w, cam_h))

    # Lane overlay from perception
    if hasattr(out, 'lane_overlay') and out.lane_overlay is not None:
        overlay = out.lane_overlay
        if overlay.shape[:2] != vis.shape[:2]:
            overlay = cv2.resize(overlay, (cam_w, cam_h))
        if overlay.ndim == 2:
            overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
        vis = cv2.addWeighted(vis, 0.65, overlay, 0.35, 0)

    # ── Project MPC trajectory using pipeline's camera model ──────────────
    mpc_pts = []
    if mpc_traj is not None and mpc_traj.shape[1] > 0:
        xs = mpc_traj[0].astype(np.float64)  # forward
        ys = mpc_traj[1].astype(np.float64)  # lateral
        rows, cols = ground_to_image_batch(pipeline, xs, ys)
        for r, c in zip(rows, cols):
            if 0 <= r < cam_h and 0 <= c < cam_w:
                mpc_pts.append((int(c), int(r)))

    # ── Project lane center line (from perception CTE + curvature) ────────
    # Lane center at ego = -cte_m (ego is cte_m off-center)
    # Lane center ahead follows curvature: y(x) = -cte + heading*x + 0.5*curv*x^2
    lookahead = pipeline.lookahead_m
    x_lane = np.linspace(1.0, lookahead, 50)
    y_lane = -cte_m + heading * x_lane + 0.5 * curvature * x_lane**2
    lane_rows, lane_cols = ground_to_image_batch(pipeline, x_lane, y_lane)
    lane_pts = []
    for r, c in zip(lane_rows, lane_cols):
        if 0 <= r < cam_h and 0 <= c < cam_w:
            lane_pts.append((int(c), int(r)))

    # ── Draw lane center (green, thick) ───────────────────────────────────
    for i in range(1, len(lane_pts)):
        cv2.line(vis, lane_pts[i-1], lane_pts[i], (0, 255, 0), 3)
    for pt in lane_pts:
        cv2.circle(vis, pt, 2, (0, 200, 0), -1)

    # ── Draw MPC trajectory (yellow, thick) ───────────────────────────────
    for i in range(1, len(mpc_pts)):
        cv2.line(vis, mpc_pts[i-1], mpc_pts[i], (0, 255, 255), 4)
    for pt in mpc_pts:
        cv2.circle(vis, pt, 6, (0, 200, 255), -1)

    # ── Draw BEV (if available) in corner ─────────────────────────────────
    if hasattr(out, 'bev_window_vis') and out.bev_window_vis is not None:
        bev = out.bev_window_vis
        if bev.shape[0] > 10:
            bev_small = cv2.resize(bev, (cam_w // 3, cam_h // 3))
            vis[0:cam_h//3, cam_w-cam_w//3:cam_w] = bev_small
    else:
        # Create a simple BEV from ground points
        bev_w, bev_h = 300, 200
        bev = np.zeros((bev_h, bev_w, 3), dtype=np.uint8)
        px_per_m = bev_h / lookahead  # scale: full height = lookahead meters
        half_w_m = 8.0
        bev_px_per_m_w = bev_w / (2 * half_w_m)

        # Draw lane center on BEV
        for i in range(len(x_lane)):
            x = x_lane[i]
            y = y_lane[i]
            r = bev_h - 1 - int(x * px_per_m)
            c = bev_w // 2 + int(y * bev_px_per_m_w)
            if 0 <= r < bev_h and 0 <= c < bev_w:
                cv2.circle(bev, (c, r), 2, (0, 255, 0), -1)

        # Draw MPC trajectory on BEV
        if mpc_traj is not None and mpc_traj.shape[1] > 0:
            for i in range(mpc_traj.shape[1]):
                x = float(mpc_traj[0, i])
                y = float(mpc_traj[1, i])
                r = bev_h - 1 - int(x * px_per_m)
                c = bev_w // 2 + int(y * bev_px_per_m_w)
                if 0 <= r < bev_h and 0 <= c < bev_w:
                    cv2.circle(bev, (c, r), 3, (0, 255, 255), -1)

        # Draw ego position (red dot at bottom center)
        cv2.circle(bev, (bev_w // 2, bev_h - 1), 5, (0, 0, 255), -1)
        cv2.putText(bev, "EGO", (bev_w // 2 - 15, bev_h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(bev, f"BEV {lookahead:.0f}m", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        bev_small = cv2.resize(bev, (cam_w // 3, cam_h // 3))
        vis[0:cam_h//3, cam_w-cam_w//3:cam_w] = bev_small

    # ── Info text ─────────────────────────────────────────────────────────
    cv2.rectangle(vis, (0, 0), (cam_w, 110), (0, 0, 0), -1)
    cv2.putText(vis, f"Spawn {spawn_idx}: CTE={cte_m:+.2f}m head={heading:+.3f} conf={conf:.2f}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 2)
    cv2.putText(vis, f"steer={steer_carla:+.3f} accel={accel:+.2f} {status} traj={len(mpc_pts)}pts",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 2)
    cv2.putText(vis, f"geom={geom_valid} curv={curvature:+.6f} lookahead={lookahead:.0f}m",
                (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(vis, "YELLOW=MPC traj  GREEN=lane center  (top-right=BEV)",
                (10, cam_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    cv2.imwrite(save_path, vis)
    print(f"  Saved: {save_path}  (mpc={len(mpc_pts)}pts, lane={len(lane_pts)}pts)")

    # Cleanup
    try:
        carla.camera.stop()
        carla.camera.destroy()
    except Exception:
        pass
    try:
        carla.vehicle.destroy()
    except Exception:
        pass
    time.sleep(1)
    return {
        "spawn": spawn_idx, "cte": cte_m, "heading": heading,
        "conf": conf, "steer": steer_carla, "status": status,
        "mpc_pts": len(mpc_pts), "lane_pts": len(lane_pts),
        "geom_valid": geom_valid,
    }


def main():
    parser = argparse.ArgumentParser(description="MPC trajectory vs lane test")
    parser.add_argument("--town", default="Town04")
    parser.add_argument("--spawns", default="0,5,10,20",
                        help="Comma-separated spawn indices")
    parser.add_argument("--speed", type=float, default=5.0)
    parser.add_argument("--lookahead", type=float, default=50.0,
                        help="BEV lookahead distance (m)")
    args = parser.parse_args()

    import logging
    logging.basicConfig(level=logging.WARNING)

    from core.carla_interface import CarlaInterface
    from perception.lane_trajectory import LaneTrajectoryPipeline, LOOKAHEAD_M
    from perception.lane_detector import LaneDetector
    from control.lane_mpc import LaneMPC, MPCConfig

    carla = CarlaInterface()
    if not carla.connect():
        print("Failed to connect")
        return
    carla.client.set_timeout(5000)
    print(f"Loading {args.town}...")
    try:
        carla.world = carla.client.load_world(args.town)
    except Exception as e:
        print(f"load_world failed ({e}), using current world")
        carla.world = carla.client.get_world()
    carla.blueprint_library = carla.world.get_blueprint_library()
    time.sleep(3)

    spawn_points = carla.world.get_map().get_spawn_points()
    print(f"Town loaded: {len(spawn_points)} spawn points")

    # Init perception with extended lookahead
    detector = LaneDetector(model_type="dsunet")
    pipeline = LaneTrajectoryPipeline(
        detector=detector,
        cam_w=640, cam_h=480,
        lookahead_m=args.lookahead,
    )
    print(f"Perception ready (lookahead={pipeline.lookahead_m}m)")

    mpc = LaneMPC(MPCConfig(
        N=20, dt=0.1, w_cte=180.0, w_heading=90.0, w_vel=80.0,
        w_steer=60.0, w_steer_rate=400.0, w_steer_jerk=150.0,
        max_steer_rate=0.25,
    ))
    print("MPC ready")

    spawn_indices = [int(s) for s in args.spawns.split(",")]
    results = []
    for idx in spawn_indices:
        if idx >= len(spawn_points):
            print(f"Spawn {idx} out of range (max {len(spawn_points)-1})")
            continue
        save_path = f"mpc_test_spawn{idx}.png"
        try:
            r = run_one_spawn(carla, idx, spawn_points, pipeline, mpc, args.speed, save_path)
            if r:
                results.append(r)
        except Exception as e:
            print(f"  Error: {e}")
            import traceback; traceback.print_exc()

    # Summary
    print("\n═══════════════════════════════════════════════════════════════════")
    print(f"{'Spawn':>6} {'CTE':>8} {'Heading':>9} {'Conf':>6} {'Steer':>8} {'MPC':>5} {'Lane':>5} {'Geom':>5} {'Status':>20}")
    print("─" * 80)
    for r in results:
        print(f"{r['spawn']:6d} {r['cte']:+8.3f} {r['heading']:+9.4f} "
              f"{r['conf']:6.3f} {r['steer']:+8.4f} {r['mpc_pts']:5d} "
              f"{r['lane_pts']:5d} {str(r['geom_valid']):>5} {r['status']:>20}")
    print("─" * 80)
    print(f"Images saved: mpc_test_spawn*.png")

    carla.cleanup()


if __name__ == "__main__":
    main()
