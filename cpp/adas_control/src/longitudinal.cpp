#include "adas/control/longitudinal.hpp"

#include "adas/core/math.hpp"

#include <algorithm>

namespace adas::control {

double resistance_ff(double v, const VehicleResistanceParams& p) noexcept {
    return p.drag_coeff * v * v + (v > 0.0 ? p.rolling_accel : 0.0);
}

double kinematic_to_command(double a_kin, double v, const VehicleResistanceParams& p) noexcept {
    return a_kin + resistance_ff(v, p);
}

SpeedStepOutput speed_step(
    double v_ref,
    double a_ref,
    double v,
    double dt,
    SpeedCtlMemory mem,
    const VehicleResistanceParams& p,
    const SpeedCtlConfig& cfg) {
    adas::core::require_finite("speed_step", v_ref, a_ref, v, dt);

    const double e = v_ref - v;
    const double ff = a_ref + (cfg.use_resistance_ff ? resistance_ff(v, p) : 0.0);
    const double unsat = ff + cfg.kp * e + mem.integral;
    double a = adas::core::clamp(unsat, cfg.a_min, cfg.a_max);

    // Conditional integration: freeze when saturated and error would deepen saturation.
    const bool saturated_same_dir =
        (unsat > cfg.a_max && e > 0.0) || (unsat < cfg.a_min && e < 0.0);
    double integral = saturated_same_dir
        ? mem.integral
        : adas::core::clamp(mem.integral + cfg.ki * e * dt, -cfg.i_max, cfg.i_max);

    // Standstill hold: hold brake and do not wind up against no-reverse.
    if (v_ref <= 0.0 && v < 0.1) {
        integral = 0.0;
        a = std::min(a, -0.5);
    }

    return SpeedStepOutput{
        .accel = a,
        .memory = SpeedCtlMemory{.integral = integral},
    };
}

}  // namespace adas::control
