#include "adas/safety/rss.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace adas::safety {

double d_lon_min(double v_rear, double v_front, const RssParams& p) noexcept {
    const double v_r = std::max(0.0, v_rear);
    const double v_f = std::max(0.0, v_front);
    const double v_r_peak = v_r + p.rho * p.a_max_lon;
    const double d = v_r * p.rho
                   + 0.5 * p.a_max_lon * (p.rho * p.rho)
                   + (v_r_peak * v_r_peak) / (2.0 * p.b_min_lon)
                   - (v_f * v_f) / (2.0 * p.b_max_lon);
    return std::max(0.0, d);
}

double d_lat_min(double v1, double v2, const RssParams& p) noexcept {
    const auto stop = [&p](double v) noexcept -> double {
        const double vr = std::max(0.0, v + p.rho * p.a_max_lat);
        return v * p.rho
             + 0.5 * p.a_max_lat * (p.rho * p.rho)
             + (vr * vr) / (2.0 * p.b_min_lat);
    };
    return std::max(p.mu, p.mu + stop(v1) + stop(v2));
}

RssResult proper_response(
    const RssActuatorCmd& cmd,
    double s_front,
    double ego_l,
    double ego_w,
    double v,
    std::span<const RssObject> objs,
    const RssParams& p,
    double v_l_ego) noexcept {
    bool lon = false;
    bool latr = false;
    bool latl = false;
    double gap_out = std::numeric_limits<double>::infinity();
    double dmin_out = 0.0;

    for (const RssObject& o : objs) {
        const double gap = o.s_rear - s_front;
        const double d_l = o.l - ego_l;  // + object is to the right
        const double lat_gap = std::abs(d_l) - 0.5 * (ego_w + o.width);
        const bool in_lane = lat_gap < 0.0;

        if (gap > -o.length && in_lane) {
            const double dm = d_lon_min(v, o.v, p);
            if (gap < dm && gap < gap_out) {
                lon = true;
                gap_out = gap;
                dmin_out = dm;
            }
        }

        if (gap < p.lat_overlap_m && gap > -(o.length + p.lat_overlap_m) - 4.5 && !in_lane) {
            const double toward_ego = (d_l > 0.0) ? v_l_ego : -v_l_ego;
            const double toward_obj = (d_l > 0.0) ? -o.v_l : o.v_l;
            const double dl = d_lat_min(toward_ego, toward_obj, p);
            if (lat_gap < dl) {
                if (d_l > 0.0) {
                    latr = true;
                } else {
                    latl = true;
                }
            }
        }
    }

    double a = cmd.accel;
    double delta = cmd.delta;
    if (lon) {
        a = std::min(a, -p.b_min_lon);
    }
    if (latr) {
        delta = std::min(delta, 0.0);
    }
    if (latl) {
        delta = std::max(delta, 0.0);
    }

    return RssResult{
        .lon_unsafe = lon,
        .lat_unsafe_right = latr,
        .lat_unsafe_left = latl,
        .gap = gap_out,
        .d_min = dmin_out,
        .cmd = RssActuatorCmd{.delta = delta, .accel = a},
    };
}

}  // namespace adas::safety
