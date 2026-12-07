#include "adas/safety/rss.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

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

void test_d_lon_exact_formula() {
    using adas::safety::d_lon_min;
    using adas::safety::RssParams;

    // Follower and leader both at 20 m/s, default params:
    // 20*0.5 + 0.5*2.5*0.25 + (20 + 1.25)^2 / 8 - 400 / 16
    // = 10 + 0.3125 + 451.5625 / 8 - 25 = 10 + 0.3125 + 56.4453125 - 25 = 41.7578125
    expect_near(d_lon_min(20.0, 20.0), 41.7578125, 1e-12, "d_lon_min(20, 20)");
    expect_true(d_lon_min(0.0, 0.0) < 2.0, "d_lon_min(0, 0) < 2.0");
    expect_true(d_lon_min(10.0, 20.0) < d_lon_min(10.0, 0.0), "faster leader reduces d_lon_min");

    // Negative velocities clamped to 0.0
    expect_near(d_lon_min(-5.0, -3.0), d_lon_min(0.0, 0.0), 1e-12, "negative speeds clamped");
    // Clamped to >= 0.0 when front vehicle is much faster
    expect_near(d_lon_min(1.0, 50.0), 0.0, 1e-12, "d_lon_min clamped at 0");

    RssParams custom{.rho = 0.8, .a_max_lon = 3.0, .b_min_lon = 5.0, .b_max_lon = 7.0};
    const double expected = 15.0 * 0.8 + 0.5 * 3.0 * 0.64
                          + (15.0 + 2.4) * (15.0 + 2.4) / 10.0
                          - 100.0 / 14.0;
    expect_near(d_lon_min(15.0, 10.0, custom), expected, 1e-12, "d_lon_min custom params");
}

void test_d_lat_exact_formula() {
    using adas::safety::d_lat_min;
    using adas::safety::RssParams;

    const RssParams p{};
    const double static_gap = d_lat_min(0.0, 0.0, p);
    expect_true(static_gap >= p.mu, "static d_lat_min >= mu");
    // stop(0) = 0 + 0.5*0.5*0.25 + 0.25^2 / 1.6 = 0.0625 + 0.0390625 = 0.1015625
    // d_lat_min(0, 0) = 0.3 + 2 * 0.1015625 = 0.503125
    expect_near(static_gap, 0.503125, 1e-12, "d_lat_min(0, 0)");
    expect_true(d_lat_min(0.0, 1.0) > static_gap + 0.5, "approaching object needs more gap");
    expect_true(p.mu <= d_lat_min(0.0, -1.0) && d_lat_min(0.0, -1.0) < static_gap,
                "receding object bounded by [mu, static]");
    expect_true(d_lat_min(1.0, 1.0) > d_lat_min(1.0, 0.0), "both approaching > one approaching");
    expect_near(d_lat_min(-10.0, -10.0), p.mu, 1e-12, "fast receding clamped at mu");
}

void test_proper_response_longitudinal_and_lateral() {
    using adas::safety::proper_response;
    using adas::safety::RssActuatorCmd;
    using adas::safety::RssObject;

    // Empty object list: passes through unchanged with +inf gap
    const std::vector<RssObject> empty;
    const auto r_empty = proper_response(RssActuatorCmd{0.1, 1.0}, 0.0, 0.0, 1.9, 15.0, empty);
    expect_true(!r_empty.lon_unsafe && !r_empty.lat_unsafe_right && !r_empty.lat_unsafe_left,
                "empty objs safe");
    expect_true(std::isinf(r_empty.gap) && r_empty.gap > 0.0, "empty gap is +inf");
    expect_near(r_empty.d_min, 0.0, 1e-12, "empty d_min is 0");
    expect_near(r_empty.cmd.accel, 1.0, 1e-12, "empty accel unchanged");
    expect_near(r_empty.cmd.delta, 0.1, 1e-12, "empty delta unchanged");

    // Near in-lane lead object triggers braking
    const std::array<RssObject, 1> near_objs = {
        RssObject{.s_rear = 8.0, .l = 0.0, .v = 5.0, .length = 4.5, .width = 1.9, .v_l = 0.0}};
    const auto r_near = proper_response(RssActuatorCmd{0.1, 1.0}, 0.0, 0.0, 1.9, 15.0, near_objs);
    expect_true(r_near.lon_unsafe, "near lead triggers lon_unsafe");
    expect_true(r_near.cmd.accel <= -4.0, "near lead enforces b_min_lon");
    expect_near(r_near.gap, 8.0, 1e-12, "near lead reports exact gap");

    // Far in-lane lead object is safe
    const std::array<RssObject, 1> far_objs = {
        RssObject{.s_rear = 150.0, .l = 0.0, .v = 5.0, .length = 4.5, .width = 1.9, .v_l = 0.0}};
    const auto r_far = proper_response(RssActuatorCmd{0.1, 1.0}, 0.0, 0.0, 1.9, 15.0, far_objs);
    expect_true(!r_far.lon_unsafe && r_far.cmd.accel == 1.0, "far lead is safe");

    // Side object on the right blocks right steering (delta > 0 -> 0)
    const std::array<RssObject, 1> side_right = {
        RssObject{.s_rear = -2.0, .l = 2.2, .v = 15.0, .length = 4.5, .width = 1.9, .v_l = 0.0}};
    const auto r_right = proper_response(RssActuatorCmd{0.1, 0.0}, 0.0, 0.0, 1.9, 15.0, side_right);
    expect_true(r_right.lat_unsafe_right && !r_right.lat_unsafe_left, "side right unsafe");
    expect_near(r_right.cmd.delta, 0.0, 1e-12, "right steering clipped to 0");

    // Side object on the left blocks left steering (delta < 0 -> 0)
    const std::array<RssObject, 1> side_left = {
        RssObject{.s_rear = -2.0, .l = -2.2, .v = 15.0, .length = 4.5, .width = 1.9, .v_l = 0.0}};
    const auto r_left = proper_response(RssActuatorCmd{-0.2, 0.0}, 0.0, 0.0, 1.9, 15.0, side_left);
    expect_true(r_left.lat_unsafe_left && !r_left.lat_unsafe_right, "side left unsafe");
    expect_near(r_left.cmd.delta, 0.0, 1e-12, "left steering clipped to 0");

    // Multiple in-lane objects: closest unsafe gap wins
    const std::array<RssObject, 2> multi_objs = {
        RssObject{.s_rear = 12.0, .l = 0.0, .v = 5.0, .length = 4.5, .width = 1.9, .v_l = 0.0},
        RssObject{.s_rear = 6.0, .l = 0.0, .v = 5.0, .length = 4.5, .width = 1.9, .v_l = 0.0},
    };
    const auto r_multi = proper_response(RssActuatorCmd{0.0, 1.0}, 0.0, 0.0, 1.9, 15.0, multi_objs);
    expect_true(r_multi.lon_unsafe, "multi objs lon_unsafe");
    expect_near(r_multi.gap, 6.0, 1e-12, "closest unsafe gap selected");
}

}  // namespace

int main() {
    test_d_lon_exact_formula();
    test_d_lat_exact_formula();
    test_proper_response_longitudinal_and_lateral();

    if (g_failures > 0) {
        std::cerr << "adas_safety_rss_test FAILED (" << g_failures << " failures)\n";
        return EXIT_FAILURE;
    }
    std::cout << "adas_safety_rss_test PASSED\n";
    return EXIT_SUCCESS;
}
