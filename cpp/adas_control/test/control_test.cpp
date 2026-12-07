#include "adas/control/longitudinal.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* label) {
    if (!cond) {
        std::cerr << "[FAIL] " << label << "\n";
        ++g_failures;
    }
}

void expect_near(double actual, double expected, double tol, const char* label) {
    if (std::isnan(actual) || std::fabs(actual - expected) > tol) {
        std::cerr << "[FAIL] " << label << ": actual=" << actual
                  << " expected=" << expected << " tol=" << tol << "\n";
        ++g_failures;
    }
}

void test_resistance_and_kinematic() {
    using adas::control::kinematic_to_command;
    using adas::control::resistance_ff;
    using adas::control::VehicleResistanceParams;

    const VehicleResistanceParams p{};
    expect_near(resistance_ff(0.0, p), 0.0, 1e-12, "resistance_ff at v=0");
    expect_near(resistance_ff(-2.0, p), 2.5e-4 * 4.0, 1e-12, "resistance_ff at v<0 (no rolling)");
    expect_near(resistance_ff(20.0, p), 2.5e-4 * 400.0 + 0.12, 1e-12, "resistance_ff at v=20");
    expect_near(kinematic_to_command(-1.5, 20.0, p), -1.5 + 0.22, 1e-12, "kinematic_to_command");
}

void test_speed_step_and_anti_windup() {
    using adas::control::speed_step;
    using adas::control::SpeedCtlConfig;
    using adas::control::SpeedCtlMemory;
    using adas::control::VehicleResistanceParams;

    const VehicleResistanceParams p{};
    const SpeedCtlConfig cfg{};
    constexpr double dt = 0.05;

    // Basic unsaturated step
    const auto out1 = speed_step(15.0, 0.2, 14.0, dt, SpeedCtlMemory{0.1}, p, cfg);
    // e = 1.0, ff = 0.2 + (2.5e-4*196 + 0.12) = 0.369
    // unsat = 0.369 + 0.8*1.0 + 0.1 = 1.269
    // integral = 0.1 + 0.25*1.0*0.05 = 0.1125
    expect_near(out1.accel, 1.269, 1e-12, "unsaturated accel");
    expect_near(out1.memory.integral, 0.1125, 1e-12, "unsaturated integral");

    // Upper saturation with positive error: integral must freeze (anti-windup)
    const auto out_sat_hi = speed_step(30.0, 0.0, 5.0, dt, SpeedCtlMemory{0.4}, p, cfg);
    expect_near(out_sat_hi.accel, cfg.a_max, 1e-12, "upper saturation clamps accel");
    expect_near(out_sat_hi.memory.integral, 0.4, 1e-12, "upper saturation freezes integral");

    // Lower saturation with negative error: integral must freeze
    const auto out_sat_lo = speed_step(0.0, 0.0, 20.0, dt, SpeedCtlMemory{-0.3}, p, cfg);
    expect_near(out_sat_lo.accel, cfg.a_min, 1e-12, "lower saturation clamps accel");
    expect_near(out_sat_lo.memory.integral, -0.3, 1e-12, "lower saturation freezes integral");

    // Integral clamping at +/- i_max
    const auto out_iclamp = speed_step(10.5, 0.0, 10.0, 10.0, SpeedCtlMemory{0.9}, p, cfg);
    expect_near(out_iclamp.memory.integral, cfg.i_max, 1e-12, "integral clamped at +i_max");

    // Standstill hold resets integral and enforces <= -0.5 m/s^2
    SpeedCtlMemory mem{0.8};
    double accel = 0.0;
    for (int i = 0; i < 100; ++i) {
        const auto res = speed_step(0.0, 0.0, 0.0, dt, mem, p, cfg);
        accel = res.accel;
        mem = res.memory;
    }
    expect_true(accel <= -0.5, "standstill holds brake <= -0.5");
    expect_near(mem.integral, 0.0, 1e-12, "standstill resets integral");

    // Non-finite input throws std::invalid_argument
    bool threw = false;
    try {
        (void)speed_step(std::numeric_limits<double>::quiet_NaN(), 0.0, 10.0, dt, mem, p, cfg);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect_true(threw, "speed_step throws on NaN");
}

void test_closed_loop_convergence() {
    using adas::control::resistance_ff;
    using adas::control::speed_step;
    using adas::control::SpeedCtlConfig;
    using adas::control::SpeedCtlMemory;
    using adas::control::VehicleResistanceParams;

    // Simple 1D point-mass closed-loop check with model mismatch
    const VehicleResistanceParams model{};
    const VehicleResistanceParams plant{.drag_coeff = 1.5 * model.drag_coeff,
                                        .rolling_accel = 2.0 * model.rolling_accel};
    const SpeedCtlConfig cfg{};
    constexpr double dt = 0.05;
    double v = 20.0;
    SpeedCtlMemory mem{};

    for (int i = 0; i < 1200; ++i) {
        const auto res = speed_step(25.0, 0.0, v, dt, mem, model, cfg);
        mem = res.memory;
        const double dv_dt = res.accel - resistance_ff(v, plant);
        v = std::max(0.0, v + dv_dt * dt);
    }
    expect_near(v, 25.0, 0.05, "closed-loop convergence with resistance mismatch");
}

}  // namespace

int main() {
    test_resistance_and_kinematic();
    test_speed_step_and_anti_windup();
    test_closed_loop_convergence();

    if (g_failures > 0) {
        std::cerr << "adas_control_test FAILED (" << g_failures << " failures)\n";
        return EXIT_FAILURE;
    }
    std::cout << "adas_control_test PASSED\n";
    return EXIT_SUCCESS;
}
