#pragma once

namespace adas::control {

/// Speed tracking PI + feed-forward configuration.
/// Exact C++20 counterpart of adas.control.longitudinal.SpeedCtlConfig (all SI units).
struct SpeedCtlConfig {
    double kp = 0.8;               ///< [1/s] proportional gain
    double ki = 0.25;              ///< [1/s^2] integral gain
    double i_max = 1.0;            ///< [m/s^2] integral contribution bound
    double a_min = -3.5;           ///< [m/s^2] nominal comfort deceleration limit
    double a_max = 2.0;            ///< [m/s^2] nominal comfort acceleration limit
    bool use_resistance_ff = true; ///< include drag + rolling resistance feed-forward
};

/// Controller memory carried between ticks.
/// Exact C++20 counterpart of adas.control.longitudinal.SpeedCtlMemory.
struct SpeedCtlMemory {
    double integral = 0.0;  ///< [m/s^2] integral term (already multiplied by ki)
};

/// Longitudinal resistance model parameters matching adas.core.types.VehicleParams defaults.
struct VehicleResistanceParams {
    double drag_coeff = 2.5e-4;   ///< [1/m] aero drag as accel per v^2
    double rolling_accel = 0.12;  ///< [m/s^2] rolling resistance
};

/// Result of a single longitudinal speed controller tick.
struct SpeedStepOutput {
    double accel = 0.0;        ///< [m/s^2] longitudinal acceleration command (LonSource::SPEED)
    SpeedCtlMemory memory{};   ///< updated controller state for the next tick
};

/// Drag + rolling resistance feed-forward acceleration [m/s^2].
/// Matches adas.control.longitudinal.resistance_ff.
[[nodiscard]] double resistance_ff(
    double v,
    const VehicleResistanceParams& p = VehicleResistanceParams{}) noexcept;

/// Convert a kinematic acceleration demand to an actuator command overcoming resistance [m/s^2].
/// Matches adas.control.longitudinal.kinematic_to_command.
[[nodiscard]] double kinematic_to_command(
    double a_kin,
    double v,
    const VehicleResistanceParams& p = VehicleResistanceParams{}) noexcept;

/// Compute one tick of FF + PI speed tracking with conditional-integration anti-windup and
/// standstill hold. Throws std::invalid_argument if any of (v_ref, a_ref, v, dt) is non-finite
/// or if config bounds are invalid (a_min > a_max or i_max < 0).
/// Matches adas.control.longitudinal.speed_step.
[[nodiscard]] SpeedStepOutput speed_step(
    double v_ref,
    double a_ref,
    double v,
    double dt,
    SpeedCtlMemory mem,
    const VehicleResistanceParams& p = VehicleResistanceParams{},
    const SpeedCtlConfig& cfg = SpeedCtlConfig{});

}  // namespace adas::control
