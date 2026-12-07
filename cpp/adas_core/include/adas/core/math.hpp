#pragma once

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace adas::core {

/// Mathematical constant pi in IEEE 754 double precision (matches Python math.pi).
inline constexpr double kPi = std::numbers::pi;
inline constexpr double kTwoPi = 2.0 * kPi;

/// Clamp x into [lo, hi]. Throws std::invalid_argument if lo > hi.
/// Matches adas.core.mathutil.clamp exactly.
constexpr double clamp(double x, double lo, double hi) {
    if (lo > hi) {
        throw std::invalid_argument("clamp: lo > hi");
    }
    return x < lo ? lo : (x > hi ? hi : x);
}

/// Wrap an angle [rad] into [-pi, pi).
/// Matches Python's `(a + math.pi) % (2.0 * math.pi) - math.pi` using floored modulo semantics.
inline double wrap_angle(double a) noexcept {
    double r = std::fmod(a + kPi, kTwoPi);
    if (r < 0.0) {
        r += kTwoPi;
    }
    // Guard floating-point rounding when small negative r + 2*pi rounds up to 2*pi.
    if (r >= kTwoPi) {
        r -= kTwoPi;
    }
    return r - kPi;
}

/// Move from prev toward target by at most max_step (max_step >= 0).
/// Matches adas.core.mathutil.rate_limit.
constexpr double rate_limit(double prev, double target, double max_step) {
    if (max_step < 0.0) {
        throw std::invalid_argument("rate_limit: max_step must be >= 0");
    }
    return prev + clamp(target - prev, -max_step, max_step);
}

/// Verify all values are finite; throws std::invalid_argument otherwise.
/// Matches adas.core.mathutil.require_finite.
template <typename... Ts>
inline void require_finite(const char* name, Ts... values) {
    auto check = [name](double v) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument(std::string(name) + ": non-finite value");
        }
    };
    (check(static_cast<double>(values)), ...);
}

}  // namespace adas::core
