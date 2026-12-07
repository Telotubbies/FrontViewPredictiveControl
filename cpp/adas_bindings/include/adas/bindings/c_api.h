#ifndef ADAS_BINDINGS_C_API_H
#define ADAS_BINDINGS_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#define ADAS_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define ADAS_API __attribute__((visibility("default")))
#else
#define ADAS_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Status codes returned by fallible C API functions
 * ============================================================================ */

typedef enum AdasStatus {
    ADAS_OK = 0,
    ADAS_ERR_NULL_PTR = -1,
    ADAS_ERR_NON_FINITE = -2,
    ADAS_ERR_INVALID_ARG = -3,
} AdasStatus;

/* ============================================================================
 * Library metadata & core math helpers (adas::core)
 * ============================================================================ */

/** Returns a static null-terminated library version string (e.g. "0.1.0"). */
ADAS_API const char* adas_native_version(void);

/** Wrap angle [rad] into [-pi, pi) matching adas.core.mathutil.wrap_angle. */
ADAS_API double adas_core_wrap_angle(double angle_rad);

/**
 * Clamp x into [lo, hi] matching adas.core.mathutil.clamp.
 * Returns ADAS_OK on success, ADAS_ERR_NULL_PTR if out_val is NULL,
 * or ADAS_ERR_INVALID_ARG if lo > hi.
 */
ADAS_API int32_t adas_core_clamp(double x, double lo, double hi, double* out_val);

/* ============================================================================
 * RSS safety envelope (adas::safety::rss)
 * All structs use explicit 8-byte alignment with no hidden padding.
 * ============================================================================ */

/** Exact C ABI mirror of adas.safety.rss.RssParams (all SI units). */
typedef struct AdasRssParams {
    double rho;            /* [s]     response time (default 0.5) */
    double a_max_lon;      /* [m/s^2] max ego accel during rho (default 2.5) */
    double b_min_lon;      /* [m/s^2] min guaranteed ego braking (default 4.0) */
    double b_max_lon;      /* [m/s^2] hardest braking of leader (default 8.0) */
    double a_max_lat;      /* [m/s^2] lateral accel during rho (default 0.5) */
    double b_min_lat;      /* [m/s^2] lateral braking (default 0.8) */
    double mu;             /* [m]     lateral fluctuation margin (default 0.3) */
    double lat_overlap_m;  /* [m]     longitudinal margin for alongside (default 1.0) */
    double ttc_min_ignore; /* [s]     unused parity placeholder (default 0.0) */
} AdasRssParams;

/** Exact C ABI mirror of adas.safety.rss.RssObject (path frame: s forward, l right). */
typedef struct AdasRssObject {
    double s_rear;  /* [m]   rear bumper longitudinal coordinate on path */
    double l;       /* [m]   lateral position (+ right) */
    double v;       /* [m/s] longitudinal speed along path */
    double length;  /* [m]   object body length */
    double width;   /* [m]   object body width */
    double v_l;     /* [m/s] lateral speed (+ right) */
} AdasRssObject;

/** Exact C ABI mirror of adas.safety.rss.RssResult (48 bytes, zero implicit padding). */
typedef struct AdasRssResult {
    double gap;               /* [m]     closest unsafe longitudinal gap (+inf if safe) */
    double d_min;             /* [m]     required safe gap for that object (0.0 if safe) */
    double out_delta;         /* [rad]   clipped steering command */
    double out_accel;         /* [m/s^2] clipped longitudinal accel command */
    int32_t lon_unsafe;       /* 0 = false, 1 = true */
    int32_t lat_unsafe_right; /* 0 = false, 1 = true */
    int32_t lat_unsafe_left;  /* 0 = false, 1 = true */
    int32_t _reserved;        /* padding to 8-byte boundary, always 0 */
} AdasRssResult;

/** Populate out_params with default RssParams values (no-op if out_params is NULL). */
ADAS_API void adas_rss_default_params(AdasRssParams* out_params);

/**
 * Minimum safe longitudinal gap [m] between follower (v_rear) and leader (v_front).
 * If params is NULL, default RssParams are used.
 */
ADAS_API double adas_rss_d_lon_min(
    double v_rear,
    double v_front,
    const AdasRssParams* params);

/**
 * Minimum safe lateral gap [m] for mutual approaching lateral speeds v1, v2.
 * If params is NULL, default RssParams are used.
 */
ADAS_API double adas_rss_d_lat_min(
    double v1,
    double v2,
    const AdasRssParams* params);

/**
 * Evaluate RSS proper response over an array of num_objs AdasRssObject entries.
 * Parameter order:
 *   1. cmd_delta   [rad]   input steering command (> 0 right)
 *   2. cmd_accel   [m/s^2] input longitudinal acceleration command
 *   3. s_front     [m]     ego front bumper longitudinal coordinate
 *   4. ego_l       [m]     ego lateral coordinate (+ right)
 *   5. ego_w       [m]     ego body width
 *   6. v_ego       [m/s]   ego longitudinal speed
 *   7. v_l_ego     [m/s]   ego lateral speed (+ right)
 *   8. objs        pointer to num_objs AdasRssObject (may be NULL when num_objs == 0)
 *   9. num_objs    number of objects in objs
 *  10. params      pointer to AdasRssParams (NULL uses defaults)
 *  11. out_result  non-NULL output pointer receiving AdasRssResult
 *
 * Returns ADAS_OK, or ADAS_ERR_NULL_PTR if out_result is NULL or (objs is NULL && num_objs > 0).
 */
ADAS_API int32_t adas_rss_proper_response(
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
    AdasRssResult* out_result);

/* ============================================================================
 * Longitudinal speed controller (adas::control::longitudinal)
 * ============================================================================ */

/** Exact C ABI mirror of adas.control.longitudinal.SpeedCtlConfig (48 bytes). */
typedef struct AdasSpeedCtlConfig {
    double kp;                 /* [1/s]   proportional gain (default 0.8) */
    double ki;                 /* [1/s^2] integral gain (default 0.25) */
    double i_max;              /* [m/s^2] integral clamp bound (default 1.0) */
    double a_min;              /* [m/s^2] comfort min accel (default -3.5) */
    double a_max;              /* [m/s^2] comfort max accel (default 2.0) */
    int32_t use_resistance_ff; /* 0 = false, non-zero = true (default 1) */
    int32_t _reserved;         /* padding to 8-byte boundary, set to 0 */
} AdasSpeedCtlConfig;

/** Resistance subset of adas.core.types.VehicleParams. */
typedef struct AdasVehicleResistance {
    double drag_coeff;    /* [1/m]   aero drag coeff per v^2 (default 2.5e-4) */
    double rolling_accel; /* [m/s^2] rolling resistance accel (default 0.12) */
} AdasVehicleResistance;

/** Output of one longitudinal speed controller tick. */
typedef struct AdasSpeedStepOutput {
    double accel;         /* [m/s^2] longitudinal acceleration command */
    double next_integral; /* [m/s^2] updated SpeedCtlMemory.integral */
} AdasSpeedStepOutput;

/** Populate out_cfg with default SpeedCtlConfig values (no-op if NULL). */
ADAS_API void adas_lon_default_config(AdasSpeedCtlConfig* out_cfg);

/** Populate out_veh with default VehicleParams resistance values (no-op if NULL). */
ADAS_API void adas_lon_default_vehicle_resistance(AdasVehicleResistance* out_veh);

/**
 * Drag + rolling resistance feed-forward [m/s^2] at speed v [m/s].
 * If veh is NULL, default VehicleParams resistance values are used.
 */
ADAS_API double adas_lon_resistance_ff(
    double v,
    const AdasVehicleResistance* veh);

/**
 * Convert kinematic acceleration demand [m/s^2] to actuator command [m/s^2].
 * If veh is NULL, default VehicleParams resistance values are used.
 */
ADAS_API double adas_lon_kinematic_to_command(
    double a_kin,
    double v,
    const AdasVehicleResistance* veh);

/**
 * Compute one tick of FF + PI speed tracking with anti-windup and standstill hold.
 * Parameter order:
 *   1. v_ref        [m/s]   reference speed
 *   2. a_ref        [m/s^2] feed-forward reference acceleration
 *   3. v            [m/s]   measured ego speed
 *   4. dt           [s]     step duration
 *   5. mem_integral [m/s^2] prior SpeedCtlMemory.integral
 *   6. veh          pointer to AdasVehicleResistance (NULL uses defaults)
 *   7. cfg          pointer to AdasSpeedCtlConfig (NULL uses defaults)
 *   8. out_step     non-NULL output pointer receiving AdasSpeedStepOutput
 *
 * Returns:
 *   ADAS_OK              on success
 *   ADAS_ERR_NULL_PTR    if out_step is NULL
 *   ADAS_ERR_NON_FINITE  if any of v_ref, a_ref, v, dt is NaN or Inf
 *   ADAS_ERR_INVALID_ARG if config bounds are invalid (a_min > a_max or i_max < 0)
 */
ADAS_API int32_t adas_lon_speed_step(
    double v_ref,
    double a_ref,
    double v,
    double dt,
    double mem_integral,
    const AdasVehicleResistance* veh,
    const AdasSpeedCtlConfig* cfg,
    AdasSpeedStepOutput* out_step);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* ADAS_BINDINGS_C_API_H */
