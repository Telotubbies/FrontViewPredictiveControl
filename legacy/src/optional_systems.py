"""
Optional systems integrator — wires dead-code modules into the runtime.

This module provides a single ``OptionalSystems`` facade that main.py can
instantiate.  Each sub-system is gated by a config flag (default OFF) so
that the existing runtime is unaffected unless the user explicitly opts in.

Systems integrated:
  1. TelemetryHub              — replaces 7 separate telemetry imports
  2. ComprehensiveTelemetry    — 80+ field telemetry with async sink
  3. LaneComplianceMetrics     — CTE RMSE, in-lane %, departure tracking
  4. WaypointFollowingMetrics  — path deviation, waypoint reach rate
  5. AvoidanceTestReport       — Euro NCAP-style obstacle avoidance report
  6. DepthEstimator            — monocular depth estimation (Depth Anything V2)
  7. BSplineLaneFitter         — B-spline lane fitting alternative
  8. GlobalRoutePlanner        — A* route planning on CARLA topology
  9. MapRenderer               — Tesla-style navigation map
 10. LaneMapFusion             — route-aware lane masking
 11. DSUNetDrivingEvaluator    — real-time DSUNet evaluation
 12. Managers layer            — modular ControlManager/PerceptionManager
 13. Node/Orchestrator         — node-based pipeline architecture
 14. LKAStep                   — alternative pipeline step
"""

from __future__ import annotations

import logging
import time
from typing import Any

# Import config flags (all default to False — systems are opt-in)
try:
    from config import (
        USE_TELEMETRY_HUB,
        TH_ENABLE_CARLA_SAMPLER,
        TH_ENABLE_CONTEXT_LOGGER,
        USE_COMPREHENSIVE_TELEMETRY,
        CT_BUFFER_SIZE,
        CT_EXPORT_INTERVAL,
        USE_LANE_COMPLIANCE,
        USE_WAYPOINT_FOLLOWING,
        LC_LANE_HALF_WIDTH_M,
        LC_DEPARTURE_THRESHOLD_M,
        WF_WAYPOINT_SPACING_M,
        WF_REACH_RADIUS_M,
        USE_AVOIDANCE_REPORT,
        AR_ENVIRONMENT,
        USE_DEPTH_ESTIMATION,
        DE_MODEL_SIZE,
        DE_MAX_RESOLUTION,
        USE_SPLINE_FITTING,
        SF_DEGREE,
        SF_NUM_CONTROL_POINTS,
        USE_ROUTE_PLANNING,
        RP_SAMPLING_RESOLUTION_M,
        RP_MAP_WIDTH,
        RP_MAP_HEIGHT,
        RP_MAP_SCALE_M_PER_PX,
        USE_DSUNET_EVAL,
        DE_LANE_DEPARTURE_THRESHOLD_M,
        USE_MANAGERS_LAYER,
        USE_NODE_ARCHITECTURE,
        USE_LKA_STEP,
        TARGET_SPEED_KMH,
        USE_TRAJECTORY_PIPELINE,
    )
except ImportError:
    # Fallback defaults if config not available
    USE_TELEMETRY_HUB = False
    TH_ENABLE_CARLA_SAMPLER = True
    TH_ENABLE_CONTEXT_LOGGER = True
    USE_COMPREHENSIVE_TELEMETRY = False
    CT_BUFFER_SIZE = 10000
    CT_EXPORT_INTERVAL = 1000
    USE_LANE_COMPLIANCE = False
    USE_WAYPOINT_FOLLOWING = False
    LC_LANE_HALF_WIDTH_M = 1.75
    LC_DEPARTURE_THRESHOLD_M = 1.75
    WF_WAYPOINT_SPACING_M = 2.0
    WF_REACH_RADIUS_M = 3.0
    USE_AVOIDANCE_REPORT = False
    AR_ENVIRONMENT = "simulation"
    USE_DEPTH_ESTIMATION = False
    DE_MODEL_SIZE = "small"
    DE_MAX_RESOLUTION = 518
    USE_SPLINE_FITTING = False
    SF_DEGREE = 3
    SF_NUM_CONTROL_POINTS = 8
    USE_ROUTE_PLANNING = False
    RP_SAMPLING_RESOLUTION_M = 2.0
    RP_MAP_WIDTH = 300
    RP_MAP_HEIGHT = 300
    RP_MAP_SCALE_M_PER_PX = 0.5
    USE_DSUNET_EVAL = False
    DE_LANE_DEPARTURE_THRESHOLD_M = 0.9
    USE_MANAGERS_LAYER = False
    USE_NODE_ARCHITECTURE = False
    USE_LKA_STEP = False
    TARGET_SPEED_KMH = 30.0
    USE_TRAJECTORY_PIPELINE = True

logger = logging.getLogger(__name__)


class OptionalSystems:
    """Facade for all optional/dead-code systems.

    Instantiated by main.py once at startup.  Each system is created only
    if its config flag is True, and all errors are caught gracefully so
    that a failure in one system never crashes the driving loop.
    """

    def __init__(self, carla_interface=None) -> None:
        self.carla = carla_interface

        # ── Telemetry ──────────────────────────────────────────────────
        self.telemetry_hub = None
        self.comprehensive_telemetry = None
        self.ct_sink = None  # AsyncTelemetrySink
        self.lane_compliance = None
        self.waypoint_following = None
        self.avoidance_report = None

        # ── Perception ─────────────────────────────────────────────────
        self.depth_estimator = None
        self.spline_fitter = None

        # ── Planning ───────────────────────────────────────────────────
        self.route_planner = None
        self.map_renderer = None
        self.lane_map_fusion = None
        self.planned_route: list | None = None

        # ── Evaluation ─────────────────────────────────────────────────
        self.dsunet_evaluator = None

        # ── Architecture alternatives ──────────────────────────────────
        self.control_manager = None
        self.perception_manager = None
        self.orchestrator = None
        self.lka_step = None

    # ═══════════════════════════════════════════════════════════════════
    #  Initialization
    # ═══════════════════════════════════════════════════════════════════

    def init_telemetry_hub(
        self,
        run_dir: str,
        map_name: str = "unknown",
        vehicle_type: str = "unknown",
        target_speed_kmh: float = 0.0,
    ) -> bool:
        """Initialize TelemetryHub (replaces 7 separate telemetry imports)."""
        try:
            from telemetry.telemetry_hub import TelemetryHub

            self.telemetry_hub = TelemetryHub(
                run_dir=run_dir,
                enable_carla_sampler=TH_ENABLE_CARLA_SAMPLER,
                enable_context_logger=TH_ENABLE_CONTEXT_LOGGER,
                map_name=map_name,
                vehicle_type=vehicle_type,
                target_speed_kmh=target_speed_kmh,
            )
            logger.info("TelemetryHub initialized → %s", run_dir)
            return True
        except Exception as e:
            logger.warning("TelemetryHub init failed: %s", e)
            return False

    def init_comprehensive_telemetry(self) -> bool:
        """Initialize ComprehensiveTelemetryCollector + async sink."""
        try:
            from metrics.telemetry_collector import (
                AsyncTelemetrySink,
                ComprehensiveTelemetryCollector,
            )

            self.comprehensive_telemetry = ComprehensiveTelemetryCollector(
                buffer_size=CT_BUFFER_SIZE,
                export_interval_frames=CT_EXPORT_INTERVAL,
            )
            self.ct_sink = AsyncTelemetrySink(
                self.comprehensive_telemetry,
                export_dir="telemetry_output",
            )
            self.ct_sink.start()
            logger.info("ComprehensiveTelemetry initialized (buffer=%d)", CT_BUFFER_SIZE)
            return True
        except Exception as e:
            logger.warning("ComprehensiveTelemetry init failed: %s", e)
            return False

    def init_advanced_metrics(self) -> bool:
        """Initialize LaneCompliance + WaypointFollowing metrics."""
        ok = False
        if USE_LANE_COMPLIANCE:
            try:
                from metrics.lane_compliance import LaneComplianceMetrics

                self.lane_compliance = LaneComplianceMetrics(
                    lane_half_width_m=LC_LANE_HALF_WIDTH_M,
                    departure_threshold_m=LC_DEPARTURE_THRESHOLD_M,
                )
                logger.info("LaneComplianceMetrics initialized")
                ok = True
            except Exception as e:
                logger.warning("LaneComplianceMetrics init failed: %s", e)

        if USE_WAYPOINT_FOLLOWING:
            try:
                from metrics.waypoint_following import WaypointFollowingMetrics

                self.waypoint_following = WaypointFollowingMetrics(
                    waypoint_spacing_m=WF_WAYPOINT_SPACING_M,
                    reach_radius_m=WF_REACH_RADIUS_M,
                )
                logger.info("WaypointFollowingMetrics initialized")
                ok = True
            except Exception as e:
                logger.warning("WaypointFollowingMetrics init failed: %s", e)
        return ok

    def init_avoidance_report(self) -> bool:
        """Initialize Euro NCAP-style avoidance test report."""
        try:
            from telemetry.avoidance_test_report import AvoidanceTestReport

            self.avoidance_report = AvoidanceTestReport(environment=AR_ENVIRONMENT)
            logger.info("AvoidanceTestReport initialized (env=%s)", AR_ENVIRONMENT)
            return True
        except Exception as e:
            logger.warning("AvoidanceTestReport init failed: %s", e)
            return False

    def init_depth_estimator(self, device: str = "auto") -> bool:
        """Initialize monocular depth estimation."""
        try:
            from perception.depth_estimation import DepthEstimator

            self.depth_estimator = DepthEstimator(
                model_size=DE_MODEL_SIZE,
                device=device,
                max_resolution=DE_MAX_RESOLUTION,
            )
            logger.info("DepthEstimator initialized (size=%s, device=%s)", DE_MODEL_SIZE, device)
            return True
        except Exception as e:
            logger.warning("DepthEstimator init failed: %s", e)
            return False

    def init_spline_fitter(self) -> bool:
        """Initialize B-spline lane fitter."""
        try:
            from perception.spline_lane_fitting import BSplineLaneFitter

            self.spline_fitter = BSplineLaneFitter(
                degree=SF_DEGREE,
                num_control_points=SF_NUM_CONTROL_POINTS,
            )
            logger.info("BSplineLaneFitter initialized (degree=%d)", SF_DEGREE)
            return True
        except Exception as e:
            logger.warning("BSplineLaneFitter init failed: %s", e)
            return False

    def init_route_planning(self, carla_map=None) -> bool:
        """Initialize route planner + map renderer + lane map fusion."""
        if carla_map is None and self.carla and self.carla.world:
            try:
                carla_map = self.carla.world.get_map()
            except Exception:
                pass
        if carla_map is None:
            logger.warning("RoutePlanning init skipped: no CARLA map")
            return False

        ok = False
        try:
            from planning.route_planner import GlobalRoutePlanner

            self.route_planner = GlobalRoutePlanner(
                carla_map,
                sampling_resolution_m=RP_SAMPLING_RESOLUTION_M,
            )
            logger.info("GlobalRoutePlanner initialized")
            ok = True
        except Exception as e:
            logger.warning("GlobalRoutePlanner init failed: %s", e)

        try:
            from planning.map_renderer import MapRenderer

            self.map_renderer = MapRenderer(
                carla_map,
                width=RP_MAP_WIDTH,
                height=RP_MAP_HEIGHT,
                scale_m_per_px=RP_MAP_SCALE_M_PER_PX,
            )
            logger.info("MapRenderer initialized (%dx%d)", RP_MAP_WIDTH, RP_MAP_HEIGHT)
            ok = True
        except Exception as e:
            logger.warning("MapRenderer init failed: %s", e)

        try:
            from planning.lane_map_fusion import LaneMapFusion

            self.lane_map_fusion = LaneMapFusion(carla_map)
            logger.info("LaneMapFusion initialized")
            ok = True
        except Exception as e:
            logger.warning("LaneMapFusion init failed: %s", e)
        return ok

    def init_dsunet_evaluator(
        self, model_path: str, world=None, vehicle=None, target_speed_kmh: float = 30.0
    ) -> bool:
        """Initialize real-time DSUNet driving evaluator."""
        if world is None and self.carla:
            world = self.carla.world
        if vehicle is None and self.carla:
            vehicle = self.carla.vehicle
        try:
            from evaluation.dsunet_driving_eval import DSUNetDrivingEvaluator

            self.dsunet_evaluator = DSUNetDrivingEvaluator(
                model_path=model_path,
                world=world,
                vehicle=vehicle,
                target_speed_kmh=target_speed_kmh,
                lane_departure_threshold_m=DE_LANE_DEPARTURE_THRESHOLD_M,
            )
            logger.info("DSUNetDrivingEvaluator initialized")
            return True
        except Exception as e:
            logger.warning("DSUNetDrivingEvaluator init failed: %s", e)
            return False

    def init_managers_layer(self, model_path: str = "", device=None) -> bool:
        """Initialize modular managers layer (alternative to monolithic main.py).

        Creates CarlaManager (wrapper around existing CarlaInterface),
        PerceptionManager, ControlManager, and DisplayManager.
        """
        ok = False

        # CarlaManager — wraps existing CarlaInterface
        try:
            from managers.carla_manager import CarlaManager

            self.carla_manager = CarlaManager(carla_interface=self.carla)
            logger.info("CarlaManager initialized (wrapper mode)")
            ok = True
        except Exception as e:
            logger.warning("CarlaManager init failed: %s", e)

        # ControlManager
        try:
            from managers.control_manager import ControlManager

            self.control_manager = ControlManager(
                target_speed_kmh=TARGET_SPEED_KMH,
                enable_safety=True,
                enable_stuck_recovery=True,
            )
            logger.info("ControlManager initialized")
            ok = True
        except Exception as e:
            logger.warning("ControlManager init failed: %s", e)

        # PerceptionManager
        try:
            from managers.perception_manager import PerceptionManager

            self.perception_manager = PerceptionManager(
                model_path=model_path or None,
                use_threading=True,
            )
            logger.info("PerceptionManager initialized")
            ok = True
        except Exception as e:
            logger.warning("PerceptionManager init failed: %s", e)

        return ok

    def init_node_architecture(
        self, adas_manager=None, pipeline=None, stuck_recovery=None,
        telemetry=None, metrics_collector=None, run_logger=None,
        realtime_stats=None, dashboard=None,
    ) -> bool:
        """Initialize node-based pipeline architecture.

        Creates a PipelineOrchestrator with all 7 nodes wired to the
        existing runtime components.
        """
        try:
            from nodes import (
                ActuatorNode,
                ArbitrationNode,
                DashboardNode,
                PerceptionNode,
                SensorNode,
                TelemetryNode,
            )
            from orchestrator import PipelineOrchestrator

            orch = PipelineOrchestrator()

            # 1. SensorNode — reads CARLA sensor data
            orch.add_node(SensorNode(self.carla))

            # 2. PerceptionNode — runs LKAPipeline.step()
            if pipeline is not None:
                orch.add_node(PerceptionNode(pipeline))

            # 3. ControlNode — pass-through (MPC runs inside PerceptionNode)
            # (skipped — no separate control node needed)

            # 4. ArbitrationNode — ADAS overrides
            orch.add_node(ArbitrationNode(
                adas=adas_manager,
                carla=self.carla,
            ))

            # 5. ActuatorNode — sends control to CARLA
            orch.add_node(ActuatorNode(
                self.carla,
                stuck_recovery=stuck_recovery,
            ))

            # 6. TelemetryNode — records to telemetry/metrics/logger
            orch.add_node(TelemetryNode(
                telemetry=telemetry,
                metrics_collector=metrics_collector,
                run_logger=run_logger,
                realtime_stats=realtime_stats,
            ))

            # 7. DashboardNode — updates GUI
            if dashboard is not None:
                orch.add_node(DashboardNode(
                    dashboard=dashboard,
                    target_speed_kmh=TARGET_SPEED_KMH,
                ))

            self.orchestrator = orch
            logger.info(
                "PipelineOrchestrator initialized with %d nodes", len(orch.nodes)
            )
            return True
        except Exception as e:
            logger.warning("Node architecture init failed: %s", e)
            return False

    def init_lka_step(self, model_path: str, device=None) -> bool:
        """Initialize alternative LKAStep pipeline."""
        try:
            from algorithms.lane_keep_assist_step import LKAStep

            self.lka_step = LKAStep(
                model_path=model_path,
                device=device,
                target_speed_kmh=TARGET_SPEED_KMH,
                use_trajectory_pipeline=USE_TRAJECTORY_PIPELINE,
            )
            logger.info("LKAStep initialized")
            return True
        except Exception as e:
            logger.warning("LKAStep init failed: %s", e)
            return False

    # ═══════════════════════════════════════════════════════════════════
    #  Per-frame update
    # ═══════════════════════════════════════════════════════════════════

    def update(
        self,
        frame_state,
        context: dict,
        vehicle=None,
        world=None,
    ) -> dict:
        """Call all active optional systems every frame.

        Returns a dict of alerts/results from the systems.
        """
        results: dict[str, Any] = {}

        # ── TelemetryHub ──
        if self.telemetry_hub:
            try:
                alerts = self.telemetry_hub.update(
                    frame_state, context, vehicle=vehicle, world=world
                )
                results["telemetry_alerts"] = alerts
            except Exception as e:
                logger.debug("TelemetryHub.update error: %s", e)

        # ── ComprehensiveTelemetry ──
        if self.comprehensive_telemetry and self.ct_sink:
            try:
                from metrics.telemetry_collector import TelemetryFrame

                frame = TelemetryFrame(
                    frame_idx=context.get("frame_idx", 0),
                    speed_ms=context.get("speed_ms", 0.0),
                    cte_m=getattr(frame_state, "cte_m", 0.0),
                    heading_err_rad=getattr(frame_state, "heading_rad", 0.0),
                    curvature=getattr(frame_state, "curvature", 0.0),
                    lane_conf=getattr(frame_state, "lane_conf", 0.0),
                    geometry_valid=getattr(frame_state, "geometry_valid", False),
                    steering=getattr(frame_state, "final_steer", 0.0),
                    throttle=getattr(frame_state, "final_throttle", 0.0),
                    brake=getattr(frame_state, "final_brake", 0.0),
                    fps=context.get("fps", 0.0),
                    loop_time_ms=context.get("loop_time_ms", 0.0),
                    vehicle_x=getattr(frame_state, "vehicle_x", 0.0),
                    vehicle_y=getattr(frame_state, "vehicle_y", 0.0),
                    vehicle_yaw=getattr(frame_state, "vehicle_yaw", 0.0),
                    aeb_active=getattr(frame_state, "aeb_active", False),
                    stuck_recovery_active=getattr(frame_state, "stuck_recovery_active", False),
                    safety_override_active=getattr(frame_state, "safety_active", False),
                )
                self.ct_sink.record(frame)
            except Exception as e:
                logger.debug("ComprehensiveTelemetry record error: %s", e)

        # ── LaneCompliance ──
        if self.lane_compliance:
            try:
                self.lane_compliance.update(
                    cte_m=getattr(frame_state, "cte_m", 0.0),
                    heading_rad=getattr(frame_state, "heading_rad", 0.0),
                    timestamp=time.time(),
                )
            except Exception as e:
                logger.debug("LaneCompliance update error: %s", e)

        # ── WaypointFollowing ──
        if self.waypoint_following:
            try:
                self.waypoint_following.update(
                    vehicle_x=getattr(frame_state, "vehicle_x", 0.0),
                    vehicle_y=getattr(frame_state, "vehicle_y", 0.0),
                    vehicle_heading_rad=getattr(frame_state, "vehicle_yaw", 0.0),
                    speed_actual_ms=context.get("speed_ms", 0.0),
                    speed_target_ms=context.get("target_speed_ms", 0.0),
                    timestamp=time.time(),
                )
            except Exception as e:
                logger.debug("WaypointFollowing update error: %s", e)

        # ── AvoidanceTestReport ──
        if self.avoidance_report:
            try:
                ttc = getattr(frame_state, "aeb_ttc", -1.0)
                if ttc > 0:
                    self.avoidance_report.record_ttc(ttc)
                if getattr(frame_state, "aeb_active", False):
                    self.avoidance_report.record_brake(
                        getattr(frame_state, "final_brake", 0.0), ttc
                    )
                self.avoidance_report.record_steer(
                    getattr(frame_state, "final_steer", 0.0), ttc
                )
                self.avoidance_report.record_speed(context.get("speed_ms", 0.0) * 3.6)
            except Exception as e:
                logger.debug("AvoidanceReport update error: %s", e)

        return results

    # ═══════════════════════════════════════════════════════════════════
    #  Depth estimation (called from perception path)
    # ═══════════════════════════════════════════════════════════════════

    def estimate_depth(self, rgb):
        """Run depth estimation if enabled. Returns depth map or None."""
        if self.depth_estimator is None:
            return None
        try:
            return self.depth_estimator.estimate(rgb)
        except Exception as e:
            logger.debug("DepthEstimator error: %s", e)
            return None

    # ═══════════════════════════════════════════════════════════════════
    #  Route planning
    # ═══════════════════════════════════════════════════════════════════

    def plan_route(self, start_transform, goal_transform):
        """Plan a route from start to goal. Returns list[RouteEntry] or None."""
        if self.route_planner is None:
            return None
        try:
            self.planned_route = self.route_planner.plan_route(start_transform, goal_transform)
            logger.info("Route planned: %d entries", len(self.planned_route))
            return self.planned_route
        except Exception as e:
            logger.warning("Route planning failed: %s", e)
            return None

    def render_nav_map(self, vehicle_x, vehicle_y, vehicle_yaw, speed_ms=0.0):
        """Render navigation map. Returns pygame.Surface or None."""
        if self.map_renderer is None:
            return None
        try:
            return self.map_renderer.render(
                vehicle_x, vehicle_y, vehicle_yaw,
                route=self.planned_route,
                speed_ms=speed_ms,
            )
        except Exception as e:
            logger.debug("MapRenderer error: %s", e)
            return None

    # ═══════════════════════════════════════════════════════════════════
    #  DSUNet evaluation
    # ═══════════════════════════════════════════════════════════════════

    def evaluate_dsunet_frame(self, rgb, frame_idx, steer=0.0, throttle=0.0, brake=0.0):
        """Run DSUNet evaluation if enabled."""
        if self.dsunet_evaluator is None:
            return None
        try:
            return self.dsunet_evaluator.evaluate_frame(
                rgb, frame_idx, steer, throttle, brake
            )
        except Exception as e:
            logger.debug("DSUNet eval error: %s", e)
            return None

    # ═══════════════════════════════════════════════════════════════════
    #  Cleanup
    # ═══════════════════════════════════════════════════════════════════

    def stop(self) -> dict:
        """Stop all active systems and collect summaries."""
        summaries: dict[str, Any] = {}

        if self.telemetry_hub:
            try:
                summaries["telemetry_hub"] = self.telemetry_hub.stop()
            except Exception as e:
                logger.warning("TelemetryHub stop error: %s", e)

        if self.ct_sink:
            try:
                self.ct_sink.stop()
                summaries["comprehensive_telemetry"] = "stopped"
            except Exception as e:
                logger.warning("CT sink stop error: %s", e)

        if self.lane_compliance:
            try:
                summaries["lane_compliance"] = self.lane_compliance.get_summary()
            except Exception:
                pass

        if self.waypoint_following:
            try:
                summaries["waypoint_following"] = self.waypoint_following.get_summary()
            except Exception:
                pass

        if self.avoidance_report:
            try:
                self.avoidance_report.save("avoidance_report.json")
                summaries["avoidance_report"] = "saved"
            except Exception as e:
                logger.warning("AvoidanceReport save error: %s", e)

        if self.dsunet_evaluator:
            try:
                # DSUNetDrivingEvaluator may have a get_report() or similar
                summaries["dsunet_eval"] = "stopped"
            except Exception:
                pass

        return summaries
