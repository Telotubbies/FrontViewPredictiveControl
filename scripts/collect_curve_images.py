#!/usr/bin/env python3
"""
Collect 100 images from random spawn points on curved roads in Town10HD_Opt.

For each spawn point:
  1. Check if the road ahead is curved (waypoint curvature > threshold)
  2. Spawn the vehicle
  3. Run perception pipeline (DSUNet → BEV → lane fit)
  4. Save camera image + BEV + lane overlay + metadata

Output: output/curve_images/ directory with:
  - {idx:03d}_cam.jpg         (camera + lane overlay)
  - {idx:03d}_bev.jpg         (bird's eye view)
  - {idx:03d}_mask.jpg        (DSUNet lane mask)
  - {idx:03d}_meta.json       (CTE, heading, curvature, conf, spawn info)
"""
import argparse
import json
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


def is_curved_road(world, spawn_transform, lookahead_m=40.0, curve_thresh=0.01):
    """Check if the road ahead from spawn point is curved.
    Returns (is_curved, max_curvature, total_curve_angle_deg)."""
    try:
        wp = world.get_map().get_waypoint(spawn_transform.location, project_to_road=True)
        if wp is None:
            return False, 0.0, 0.0

        # Sample waypoints ahead and compute total heading change
        wps = []
        current = wp
        dist = 0.0
        while current is not None and dist < lookahead_m:
            wps.append(current)
            next_wps = current.next(2.0)
            if not next_wps:
                break
            current = next_wps[0]
            dist += 2.0

        if len(wps) < 5:
            return False, 0.0, 0.0

        # Compute total heading change
        headings = []
        for w in wps:
            h = w.transform.rotation.yaw
            headings.append(h)

        # Total absolute heading change (degrees)
        total_change = 0.0
        max_curv = 0.0
        for i in range(1, len(headings)):
            dh = headings[i] - headings[i - 1]
            # Normalize to [-180, 180]
            while dh > 180:
                dh -= 360
            while dh < -180:
                dh += 360
            total_change += abs(dh)
            curv = abs(dh) / 2.0  # degrees per meter
            max_curv = max(max_curv, curv)

        return total_change > 15.0, max_curv, total_change
    except Exception:
        return False, 0.0, 0.0


def main():
    parser = argparse.ArgumentParser(description="Collect curve road images")
    parser.add_argument("--town", default="Town10HD_Opt")
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--output-dir", default="output/curve_images")
    parser.add_argument("--frames-per-spawn", type=int, default=5,
                        help="Images to capture per spawn point")
    parser.add_argument("--curve-thresh-deg", type=float, default=15.0,
                        help="Min total heading change (deg) to count as curved")
    args = parser.parse_args()

    import logging
    logging.basicConfig(level=logging.WARNING)

    os.makedirs(args.output_dir, exist_ok=True)

    # ── 1. Connect CARLA ──────────────────────────────────────────────────
    import carla as carla_pkg
    from core.carla_interface import CarlaInterface

    carla = CarlaInterface()
    if not carla.connect():
        print("Failed to connect to CARLA")
        return
    print(f"Connected to CARLA, loading {args.town}...")

    carla.world = carla.client.load_world(args.town)
    carla.blueprint_library = carla.world.get_blueprint_library()
    time.sleep(3)

    # ── 2. Get all spawn points ───────────────────────────────────────────
    spawn_points = carla.world.get_map().get_spawn_points()
    print(f"Total spawn points: {len(spawn_points)}")

    # ── 3. Filter curved spawn points ─────────────────────────────────────
    curved_spawns = []
    for i, sp in enumerate(spawn_points):
        is_curved, max_curv, total_change = is_curved_road(
            carla.world, sp, lookahead_m=40.0
        )
        if is_curved and total_change > args.curve_thresh_deg:
            curved_spawns.append({
                "index": i,
                "location": sp,
                "total_curve_deg": total_change,
                "max_curvature": max_curv,
            })

    print(f"Curved spawn points: {len(curved_spawns)} (threshold={args.curve_thresh_deg}°)")
    if not curved_spawns:
        print("No curved roads found! Lowering threshold...")
        for i, sp in enumerate(spawn_points):
            is_curved, max_curv, total_change = is_curved_road(
                carla.world, sp, lookahead_m=40.0
            )
            if total_change > 5.0:
                curved_spawns.append({
                    "index": i,
                    "location": sp,
                    "total_curve_deg": total_change,
                    "max_curvature": max_curv,
                })
        print(f"Found {len(curved_spawns)} with lower threshold")

    if not curved_spawns:
        print("ERROR: No suitable spawn points found")
        carla.cleanup()
        return

    # Sort by curvature (most curved first) then shuffle for variety
    curved_spawns.sort(key=lambda x: x["total_curve_deg"], reverse=True)
    rng = np.random.RandomState(42)
    rng.shuffle(curved_spawns)

    # ── 4. Init perception pipeline ───────────────────────────────────────
    from perception.lane_trajectory import LaneTrajectoryPipeline
    from perception.lane_detector import LaneDetector

    detector = LaneDetector(model_type="dsunet")
    pipeline = LaneTrajectoryPipeline(detector=detector)
    print("Perception pipeline initialized (DSUNet)")

    # ── 5. Camera setup ───────────────────────────────────────────────────
    camera_queue: queue.Queue = queue.Queue(maxsize=2)

    def camera_callback(image):
        try:
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = array.reshape((480, 640, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]  # BGR → RGB
            try:
                camera_queue.get_nowait()
                camera_queue.put_nowait(array)
            except queue.Empty:
                camera_queue.put_nowait(array)
        except Exception:
            pass

    # ── 6. Collect images ─────────────────────────────────────────────────
    images_collected = 0
    spawn_idx = 0

    print(f"\nCollecting {args.num_images} images from curved roads...")
    print(f"{'idx':>4} | {'spawn':>5} | {'curve°':>7} | {'cte':>7} | {'head':>7} | {'conf':>5} | {'geom'}")
    print("-" * 65)

    try:
        while images_collected < args.num_images and spawn_idx < len(curved_spawns):
            spawn_info = curved_spawns[spawn_idx]
            spawn_idx += 1

            # Spawn vehicle at this point
            try:
                bp = carla.blueprint_library.find("vehicle.lincoln.mkz_2017")
                carla.vehicle = carla.world.spawn_actor(bp, spawn_info["location"])
                if carla.vehicle is None:
                    continue
                carla.world.tick()
                time.sleep(0.5)
            except Exception as e:
                continue

            # Setup camera
            try:
                cam_bp = carla.blueprint_library.find("sensor.camera.rgb")
                cam_bp.set_attribute("image_size_x", "640")
                cam_bp.set_attribute("image_size_y", "480")
                cam_bp.set_attribute("fov", "90")
                cam_bp.set_attribute("sensor_tick", "0.033")

                transform = carla_pkg.Transform(
                    carla_pkg.Location(x=1.5, z=2.0),
                    carla_pkg.Rotation(pitch=-8.0),
                )
                carla.camera = carla.world.spawn_actor(
                    cam_bp, transform, attach_to=carla.vehicle
                )
                carla.camera.listen(camera_callback)
                time.sleep(0.3)
            except Exception as e:
                print(f"  Camera setup failed: {e}")
                try:
                    carla.vehicle.destroy()
                except Exception:
                    pass
                continue

            # Capture frames_per_spawn images
            for frame_in_spawn in range(args.frames_per_spawn):
                if images_collected >= args.num_images:
                    break

                try:
                    rgb = camera_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                # Run perception
                try:
                    out = pipeline.process(rgb, world=carla.world, vehicle=carla.vehicle)
                except Exception as e:
                    continue

                cte_m = float(out.cte)
                heading = float(out.heading_err)
                curvature = float(out.curvature)
                conf = float(out.confidence)
                geom_valid = bool(out.geometry_valid)

                # Get visualization outputs from pipeline
                cam_overlay = getattr(out, "lane_overlay", None)
                bev_vis = getattr(out, "bev_window_vis", None)
                mask = getattr(out, "lane_mask", None)

                # If no overlay from pipeline, create a simple one
                if cam_overlay is None:
                    cam_overlay = rgb.copy()

                # Convert RGB → BGR for OpenCV save
                if cam_overlay.ndim == 3 and cam_overlay.shape[2] == 3:
                    cam_bgr = cv2.cvtColor(cam_overlay, cv2.COLOR_RGB2BGR)
                else:
                    cam_bgr = cam_overlay

                # Save images
                idx_str = f"{images_collected:03d}"
                cam_path = os.path.join(args.output_dir, f"{idx_str}_cam.jpg")
                cv2.imwrite(cam_path, cam_bgr)

                if bev_vis is not None:
                    bev_path = os.path.join(args.output_dir, f"{idx_str}_bev.jpg")
                    cv2.imwrite(bev_path, bev_vis)

                if mask is not None:
                    mask_path = os.path.join(args.output_dir, f"{idx_str}_mask.jpg")
                    if mask.ndim == 2:
                        mask_color = cv2.applyColorMap(
                            (mask * 255).astype(np.uint8), cv2.COLORMAP_JET
                        )
                        cv2.imwrite(mask_path, mask_color)
                    else:
                        cv2.imwrite(mask_path, mask)

                # Save metadata
                meta = {
                    "idx": images_collected,
                    "spawn_index": spawn_info["index"],
                    "total_curve_deg": round(spawn_info["total_curve_deg"], 2),
                    "max_curvature": round(spawn_info["max_curvature"], 6),
                    "cte_m": round(cte_m, 4),
                    "heading_rad": round(heading, 4),
                    "curvature": round(curvature, 6),
                    "lane_conf": round(conf, 4),
                    "geometry_valid": geom_valid,
                    "frame_in_spawn": frame_in_spawn,
                }
                meta_path = os.path.join(args.output_dir, f"{idx_str}_meta.json")
                with open(meta_path, "w") as f:
                    json.dump(meta, f, indent=2)

                images_collected += 1
                print(
                    f"{images_collected:4d} | {spawn_info['index']:5d} | "
                    f"{spawn_info['total_curve_deg']:7.1f} | "
                    f"{cte_m:+7.3f} | {heading:+7.4f} | {conf:5.3f} | {geom_valid}"
                )

                # Small delay between frames
                time.sleep(0.15)

            # Cleanup this spawn
            try:
                carla.camera.stop()
                carla.camera.destroy()
            except Exception:
                pass
            try:
                carla.vehicle.destroy()
            except Exception:
                pass
            time.sleep(0.3)

    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        try:
            if hasattr(carla, "camera") and carla.camera:
                carla.camera.destroy()
        except Exception:
            pass
        try:
            if hasattr(carla, "vehicle") and carla.vehicle:
                carla.vehicle.destroy()
        except Exception:
            pass
        carla.cleanup()

    # ── 7. Summary ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Collected {images_collected} images → {args.output_dir}/")
    print(f"Files per image: _cam.jpg, _bev.jpg, _mask.jpg, _meta.json")

    # Load all metadata and show stats
    metas = []
    for i in range(images_collected):
        mp = os.path.join(args.output_dir, f"{i:03d}_meta.json")
        if os.path.exists(mp):
            with open(mp) as f:
                metas.append(json.load(f))

    if metas:
        ctes = [m["cte_m"] for m in metas]
        confs = [m["lane_conf"] for m in metas]
        curves = [m["total_curve_deg"] for m in metas]
        geoms = [m["geometry_valid"] for m in metas]

        print(f"\n── Statistics ──")
        print(f"Spawn points used:    {len(set(m['spawn_index'] for m in metas))}")
        print(f"Curve range:          {min(curves):.1f}° – {max(curves):.1f}° (mean={np.mean(curves):.1f}°)")
        print(f"CTE:                  mean={np.mean(ctes):+.3f}m  std={np.std(ctes):.3f}m  "
              f"range=[{min(ctes):+.3f}, {max(ctes):+.3f}]")
        print(f"Confidence:           mean={np.mean(confs):.3f}  min={np.min(confs):.3f}")
        print(f"Geometry valid:       {sum(geoms)}/{len(geoms)} ({100*sum(geoms)/len(geoms):.0f}%)")


if __name__ == "__main__":
    main()
