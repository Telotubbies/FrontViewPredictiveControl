#pragma once

#include <span>

namespace adas::safety {

/// Responsibility-Sensitive Safety parameters (Shalev-Shwartz et al. 2017).
/// Exact C++20 counterpart of adas.safety.rss.RssParams (all SI units).
struct RssParams {
    double rho = 0.5;            ///< [s] response time
    double a_max_lon = 2.5;      ///< [m/s^2] max ego acceleration during rho
    double b_min_lon = 4.0;      ///< [m/s^2] ego braking guaranteed to apply
    double b_max_lon = 8.0;      ///< [m/s^2] hardest braking of the leading vehicle
    double a_max_lat = 0.5;      ///< [m/s^2] lateral acceleration during rho
    double b_min_lat = 0.8;      ///< [m/s^2] lateral braking
    double mu = 0.3;             ///< [m] lateral fluctuation margin
    double lat_overlap_m = 1.0;  ///< [m] longitudinal margin for "alongside"
    double ttc_min_ignore = 0.0;
};

/// Tracked object in the ego path frame (s forward, l right).
/// Exact C++20 counterpart of adas.safety.rss.RssObject.
struct RssObject {
    double s_rear = 0.0;  ///< [m] rear of the object along the path
    double l = 0.0;       ///< [m] lateral position (+ right)
    double v = 0.0;       ///< [m/s] longitudinal speed along the path
    double length = 0.0;  ///< [m] object length
    double width = 0.0;   ///< [m] object width
    double v_l = 0.0;     ///< [m/s] lateral speed (+ right)
};

/// Longitudinal and lateral actuator command subset checked/clipped by RSS.
struct RssActuatorCmd {
    double delta = 0.0;  ///< road-wheel steering angle [rad], > 0 = right
    double accel = 0.0;  ///< longitudinal acceleration command [m/s^2]
};

/// Output of RSS proper response check.
/// Exact C++20 counterpart of adas.safety.rss.RssResult.
struct RssResult {
    bool lon_unsafe = false;
    bool lat_unsafe_right = false;
    bool lat_unsafe_left = false;
    double gap = 0.0;
    double d_min = 0.0;
    RssActuatorCmd cmd{};
};

/// Minimum safe longitudinal gap [m] between follower (v_rear) and leader (v_front).
[[nodiscard]] double d_lon_min(
    double v_rear,
    double v_front,
    const RssParams& p = RssParams{}) noexcept;

/// Minimum safe lateral gap [m]; v1 and v2 are lateral speeds towards each other (+ towards, - away).
[[nodiscard]] double d_lat_min(
    double v1,
    double v2,
    const RssParams& p = RssParams{}) noexcept;

/// Apply the RSS proper response to the stack's actuator command.
[[nodiscard]] RssResult proper_response(
    const RssActuatorCmd& cmd,
    double s_front,
    double ego_l,
    double ego_w,
    double v,
    std::span<const RssObject> objs,
    const RssParams& p = RssParams{},
    double v_l_ego = 0.0) noexcept;

}  // namespace adas::safety
