#include "adas/core/math.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

int g_failures = 0;

void expect_near(double actual, double expected, double tol, const char* label) {
    if (std::isnan(actual) || std::fabs(actual - expected) > tol) {
        std::cerr << "[FAIL] " << label << ": actual=" << actual
                  << " expected=" << expected << " tol=" << tol << "\n";
        ++g_failures;
    }
}

void expect_true(bool cond, const char* label) {
    if (!cond) {
        std::cerr << "[FAIL] " << label << "\n";
        ++g_failures;
    }
}

void test_constants() {
    expect_near(adas::core::kPi, 3.14159265358979323846, 1e-15, "kPi");
    expect_near(adas::core::kTwoPi, 6.28318530717958647692, 1e-15, "kTwoPi");
}

void test_clamp() {
    expect_near(adas::core::clamp(5.0, 0.0, 10.0), 5.0, 0.0, "clamp inside");
    expect_near(adas::core::clamp(-2.5, 0.0, 10.0), 0.0, 0.0, "clamp low");
    expect_near(adas::core::clamp(12.5, 0.0, 10.0), 10.0, 0.0, "clamp high");
    expect_near(adas::core::clamp(3.0, 3.0, 3.0), 3.0, 0.0, "clamp equal bounds");

    bool threw = false;
    try {
        (void)adas::core::clamp(0.0, 2.0, 1.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect_true(threw, "clamp throws when lo > hi");
}

void test_wrap_angle() {
    using adas::core::kPi;
    using adas::core::wrap_angle;

    expect_near(wrap_angle(0.0), 0.0, 1e-15, "wrap 0");
    expect_near(wrap_angle(-kPi), -kPi, 1e-15, "wrap -pi");
    expect_near(wrap_angle(kPi), -kPi, 1e-15, "wrap +pi -> -pi");
    expect_near(wrap_angle(3.0 * kPi), -kPi, 1e-14, "wrap 3pi -> -pi");
    expect_near(wrap_angle(-3.0 * kPi / 2.0), kPi / 2.0, 1e-14, "wrap -3pi/2 -> pi/2");
    expect_near(wrap_angle(3.0 * kPi / 2.0), -kPi / 2.0, 1e-14, "wrap 3pi/2 -> -pi/2");
    expect_near(wrap_angle(-2.0 * kPi), 0.0, 1e-14, "wrap -2pi -> 0");
    expect_near(wrap_angle(2.0 * kPi + 0.25), 0.25, 1e-14, "wrap 2pi + 0.25");

    // Verify result is always in [-pi, pi) across a wide sweep
    for (int i = -1000; i <= 1000; ++i) {
        const double a = static_cast<double>(i) * 0.137;
        const double w = wrap_angle(a);
        expect_true(w >= -kPi && w < kPi, "wrap_angle range [-pi, pi)");
    }
}

void test_rate_limit_and_require_finite() {
    expect_near(adas::core::rate_limit(1.0, 5.0, 0.5), 1.5, 1e-15, "rate_limit up");
    expect_near(adas::core::rate_limit(1.0, -5.0, 0.5), 0.5, 1e-15, "rate_limit down");
    expect_near(adas::core::rate_limit(1.0, 1.2, 0.5), 1.2, 1e-15, "rate_limit within step");

    bool threw_rl = false;
    try {
        (void)adas::core::rate_limit(0.0, 1.0, -0.1);
    } catch (const std::invalid_argument&) {
        threw_rl = true;
    }
    expect_true(threw_rl, "rate_limit negative max_step throws");

    adas::core::require_finite("ok", 0.0, -1.0, 1e10);

    bool threw_nan = false;
    try {
        adas::core::require_finite("nan", 1.0, std::numeric_limits<double>::quiet_NaN());
    } catch (const std::invalid_argument&) {
        threw_nan = true;
    }
    expect_true(threw_nan, "require_finite throws on NaN");

    bool threw_inf = false;
    try {
        adas::core::require_finite("inf", std::numeric_limits<double>::infinity());
    } catch (const std::invalid_argument&) {
        threw_inf = true;
    }
    expect_true(threw_inf, "require_finite throws on Inf");
}

}  // namespace

int main() {
    test_constants();
    test_clamp();
    test_wrap_angle();
    test_rate_limit_and_require_finite();

    if (g_failures > 0) {
        std::cerr << "adas_core_test FAILED (" << g_failures << " failures)\n";
        return EXIT_FAILURE;
    }
    std::cout << "adas_core_test PASSED\n";
    return EXIT_SUCCESS;
}
