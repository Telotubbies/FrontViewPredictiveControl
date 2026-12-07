#include "adas/bindings/c_api.h"

#include "adas/control/longitudinal.hpp"
#include "adas/core/math.hpp"
#include "adas/safety/rss.hpp"

#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

adas::safety::RssParams to_cpp_rss_params(const AdasRssParams* p) noexcept {
    if (p == nullptr) {
        return adas::safety::RssParams{};
    }
    return adas::safety::RssParams{
        .rho = p->rho,
        .a_max_lon = p->a_max_lon,
        .b_min_lon = p->b_min_lon,
        .b_max_lon = p->b_max_lon,
        .a_max_lat = p->a_max_lat,
        .b_min_lat = p->b_min_lat,
        .mu = p->mu,
        .lat_overlap_m = p->lat_overlap_m,
        .ttc_min_ignore = p->ttc_min_ignore,
    };
}

adas::control::VehicleResistanceParams to_cpp_vehicle(const AdasVehicleResistance* veh) noexcept {
    if (veh == nullptr) {
        return adas::control::VehicleResistanceParams{};
    }
    return adas::control::VehicleResistanceParams{
        .drag_coeff = veh->drag_coeff,
        .rolling_accel = veh->rolling_accel,
    };
}

adas::control::SpeedCtlConfig to_cpp_speed_cfg(const AdasSpeedCtlConfig* cfg) noexcept {
    if (cfg == nullptr) {
        return adas::control::SpeedCtlConfig{};
    }
    return adas::control::SpeedCtlConfig{
        .kp = cfg->kp,
        .ki = cfg->ki,
        .i_max = cfg->i_max,
        .a_min = cfg->a_min,
        .a_max = cfg->a_max,
        .use_resistance_ff = (cfg->use_resistance_ff != 0),
    };
}

}  // namespace

extern "C" {

const char* adas_native_version(void) {
    return "0.1.0";
}

double adas_core_wrap_angle(double angle_rad) {
    return adas::core::wrap_angle(angle_rad);
}

int32_t adas_core_clamp(double x, double lo, double hi, double* out_val) {
    if (out_val == nullptr) {
        return ADAS_ERR_NULL_PTR;
    }
    if (lo > hi) {
        return ADAS_ERR_INVALID_ARG;
    }
    *out_val = adas::core::clamp(x, lo, hi);
    return ADAS_OK;
}

void adas_rss_default_params(AdasRssParams* out_params) {
    if (out_params == nullptr) {
        return;
    }
    const adas::safety::RssParams d{};
    out_params->rho = d.rho;
    out_params->a_max_lon = d.a_max_lon;
    out_params->b_min_lon = d.b_min_lon;
    out_params->b_max_lon = d.b_max_lon;
    out_params->a_max_lat = d.a_max_lat;
    out_params->b_min_lat = d.b_min_lat;
    out_params->mu = d.mu;
    out_params->lat_overlap_m = d.lat_overlap_m;
    out_params->ttc_min_ignore = d.ttc_min_ignore;
}

double adas_rss_d_lon_min(double v_rear, double v_front, const AdasRssParams* params) {
    return adas::safety::d_lon_min(v_rear, v_front, to_cpp_rss_params(params));
}

double adas_rss_d_lat_min(double v1, double v2, const AdasRssParams* params) {
    return adas::safety::d_lat_min(v1, v2, to_cpp_rss_params(params));
}

int32_t adas_rss_proper_response(
    double cmd_delta,
    double cmd_accel,
    double s_front,
    double ego_l,
    double ego_w,
    double v_ego,
    double v_l_ego,
    const AdasRssObject* objs,
    size_t num_objs,
    const AdasRssParams* params,
    AdasRssResult* out_result) {
    if (out_result == nullptr) {
        return ADAS_ERR_NULL_PTR;
    }
    if (num_objs > 0 && objs == nullptr) {
        return ADAS_ERR_NULL_PTR;
    }

    // AdasRssObject and adas::safety::RssObject have identical field layouts, but convert
    // explicitly to avoid strict-aliasing UB across the C/C++ boundary.
    std::vector<adas::safety::RssObject> cpp_objs;
    cpp_objs.reserve(num_objs);
    for (size_t i = 0; i < num_objs; ++i) {
        cpp_objs.push_back(adas::safety::RssObject{
            .s_rear = objs[i].s_rear,
            .l = objs[i].l,
            .v = objs[i].v,
            .length = objs[i].length,
            .width = objs[i].width,
            .v_l = objs[i].v_l,
        });
    }

    const adas::safety::RssResult res = adas::safety::proper_response(
        adas::safety::RssActuatorCmd{.delta = cmd_delta, .accel = cmd_accel},
        s_front,
        ego_l,
        ego_w,
        v_ego,
        std::span<const adas::safety::RssObject>(cpp_objs),
        to_cpp_rss_params(params),
        v_l_ego);

    out_result->gap = res.gap;
    out_result->d_min = res.d_min;
    out_result->out_delta = res.cmd.delta;
    out_result->out_accel = res.cmd.accel;
    out_result->lon_unsafe = res.lon_unsafe ? 1 : 0;
    out_result->lat_unsafe_right = res.lat_unsafe_right ? 1 : 0;
    out_result->lat_unsafe_left = res.lat_unsafe_left ? 1 : 0;
    out_result->_reserved = 0;
    return ADAS_OK;
}

void adas_lon_default_config(AdasSpeedCtlConfig* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    const adas::control::SpeedCtlConfig d{};
    out_cfg->kp = d.kp;
    out_cfg->ki = d.ki;
    out_cfg->i_max = d.i_max;
    out_cfg->a_min = d.a_min;
    out_cfg->a_max = d.a_max;
    out_cfg->use_resistance_ff = d.use_resistance_ff ? 1 : 0;
    out_cfg->_reserved = 0;
}

void adas_lon_default_vehicle_resistance(AdasVehicleResistance* out_veh) {
    if (out_veh == nullptr) {
        return;
    }
    const adas::control::VehicleResistanceParams d{};
    out_veh->drag_coeff = d.drag_coeff;
    out_veh->rolling_accel = d.rolling_accel;
}

double adas_lon_resistance_ff(double v, const AdasVehicleResistance* veh) {
    return adas::control::resistance_ff(v, to_cpp_vehicle(veh));
}

double adas_lon_kinematic_to_command(double a_kin, double v, const AdasVehicleResistance* veh) {
    return adas::control::kinematic_to_command(a_kin, v, to_cpp_vehicle(veh));
}

int32_t adas_lon_speed_step(
    double v_ref,
    double a_ref,
    double v,
    double dt,
    double mem_integral,
    const AdasVehicleResistance* veh,
    const AdasSpeedCtlConfig* cfg,
    AdasSpeedStepOutput* out_step) {
    if (out_step == nullptr) {
        return ADAS_ERR_NULL_PTR;
    }
    if (!std::isfinite(v_ref) || !std::isfinite(a_ref)
        || !std::isfinite(v) || !std::isfinite(dt)) {
        return ADAS_ERR_NON_FINITE;
    }

    const adas::control::SpeedCtlConfig cpp_cfg = to_cpp_speed_cfg(cfg);
    if (cpp_cfg.a_min > cpp_cfg.a_max || cpp_cfg.i_max < 0.0) {
        return ADAS_ERR_INVALID_ARG;
    }

    try {
        const adas::control::SpeedStepOutput out = adas::control::speed_step(
            v_ref,
            a_ref,
            v,
            dt,
            adas::control::SpeedCtlMemory{.integral = mem_integral},
            to_cpp_vehicle(veh),
            cpp_cfg);
        out_step->accel = out.accel;
        out_step->next_integral = out.memory.integral;
        return ADAS_OK;
    } catch (const std::invalid_argument&) {
        return ADAS_ERR_INVALID_ARG;
    }
}

}  // extern "C"
