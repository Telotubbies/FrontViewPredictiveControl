"""Tests for virtual ECU and CAN-FD digital twin (adas/canbus)."""
from __future__ import annotations

import json

from adas.canbus import (
    CAN_ID_ADAS_CMD,
    CAN_ID_ECU_DIAG,
    CAN_ID_VEH_STATE,
    DTC_ALIVE_STALL,
    DTC_CRC_FAIL,
    DTC_DROPPED,
    DTC_STALE,
    AdasCmdFrame,
    CanBusState,
    CanError,
    CanFaultConfig,
    EcuDiagFrame,
    VehStateFrame,
    VirtualCanBus,
    bus_step,
    can_diag_dict,
    clear_dtc,
    crc8,
    decode_adas_cmd,
    decode_ecu_diag,
    decode_veh_state,
    encode_adas_cmd,
    encode_ecu_diag,
    encode_veh_state,
)


def test_crc8_j1850_standard_vector() -> None:
    # SAE J1850 standard check value for b"123456789" is 0x4B? No, CRC-8-SAE-J1850 is 0x4B.
    assert crc8(b"123456789") == 0x4B
    assert crc8(b"\x00\x00\x00\x00") == 0x59


def test_adas_cmd_round_trip() -> None:
    frame = AdasCmdFrame(
        delta_rad=0.125,
        accel_mps2=-2.5,
        aeb_active=True,
        state_code=3,
        alive_cnt=7,
    )
    payload = encode_adas_cmd(frame)
    assert len(payload) == 12
    decoded, err = decode_adas_cmd(payload)
    assert err == CanError.OK
    assert decoded is not None
    assert abs(decoded.delta_rad - 0.125) < 1e-6
    assert abs(decoded.accel_mps2 - (-2.5)) < 1e-6
    assert decoded.aeb_active is True
    assert decoded.state_code == 3
    assert decoded.alive_cnt == 7
    assert CAN_ID_ADAS_CMD == 0x101


def test_veh_state_round_trip() -> None:
    frame = VehStateFrame(
        v_mps=15.25,
        yaw_rate=-0.08,
        delta_meas=0.05,
        a_meas=0.75,
        alive_cnt=15,
    )
    payload = encode_veh_state(frame)
    assert len(payload) == 18
    decoded, err = decode_veh_state(payload)
    assert err == CanError.OK
    assert decoded is not None
    assert abs(decoded.v_mps - 15.25) < 1e-5
    assert abs(decoded.yaw_rate - (-0.08)) < 1e-6
    assert abs(decoded.delta_meas - 0.05) < 1e-6
    assert abs(decoded.a_meas - 0.75) < 1e-6
    assert decoded.alive_cnt == 15
    assert CAN_ID_VEH_STATE == 0x102


def test_ecu_diag_round_trip() -> None:
    frame = EcuDiagFrame(
        bus_load_pct=32.5,
        drop_count=1,
        crc_err_count=2,
        stale_count=3,
        dtc_mask=DTC_CRC_FAIL | DTC_STALE,
        alive_cnt=9,
    )
    payload = encode_ecu_diag(frame)
    assert len(payload) == 16
    decoded, err = decode_ecu_diag(payload)
    assert err == CanError.OK
    assert decoded is not None
    assert abs(decoded.bus_load_pct - 32.5) < 1e-5
    assert decoded.drop_count == 1
    assert decoded.crc_err_count == 2
    assert decoded.stale_count == 3
    assert decoded.dtc_mask == (DTC_CRC_FAIL | DTC_STALE)
    assert decoded.alive_cnt == 9
    assert CAN_ID_ECU_DIAG == 0x103


def test_crc8_corruption_detected() -> None:
    payload = bytearray(encode_adas_cmd(AdasCmdFrame(0.1, 0.2, False, 1, 0)))
    payload[-1] ^= 0xFF
    decoded, err = decode_adas_cmd(bytes(payload))
    assert decoded is None
    assert err == CanError.CRC_FAIL

    bad_len, err_len = decode_veh_state(b"\x01\x02")
    assert bad_len is None
    assert err_len == CanError.CRC_FAIL


def test_alive_counter_rollover_and_nominal_pass() -> None:
    bus = VirtualCanBus()
    for i in range(20):
        frame = AdasCmdFrame(0.01 * i, 0.5, False, 1, i % 16)
        rx, err = bus.step(frame, t_s=i * 0.05)
        assert err == CanError.OK
        assert rx is not None
        assert rx.alive_cnt == (i % 16)
    assert bus.state.healthy is True
    assert bus.state.alive_cnt == 3
    assert bus.state.dtc_mask == 0
    assert bus.state.drop_count == 0
    assert bus.state.crc_err_count == 0
    assert bus.state.stale_count == 0


def test_stale_timestamp_timeout_sets_unhealthy_and_dtc() -> None:
    cfg = CanFaultConfig(stale_timeout_s=0.15)
    state = CanBusState()
    f0 = AdasCmdFrame(0.0, 0.0, False, 1, 0)
    state, rx0, err0 = bus_step(state, f0, t_s=0.0, fault_cfg=cfg)
    assert err0 == CanError.OK
    assert rx0 is not None
    assert state.healthy is True

    f1 = AdasCmdFrame(0.0, 0.0, False, 1, 1)
    state, rx1, err1 = bus_step(state, f1, t_s=0.25, fault_cfg=cfg)
    assert err1 == CanError.STALE
    assert rx1 is None
    assert state.healthy is False
    assert state.stale_count == 1
    assert state.dtc_mask & DTC_STALE


def test_deterministic_fault_injection_drop_corrupt_freeze() -> None:
    cfg = CanFaultConfig(
        drop_every=3,
        corrupt_crc_at=(1,),
        freeze_at=(3,),
        latency_s=0.012,
        stale_timeout_s=0.5,
    )
    state = CanBusState()
    errors: list[CanError] = []
    for i in range(5):
        frame = AdasCmdFrame(0.1, -0.5, False, 2, i % 16)
        state, _, err = bus_step(state, frame, t_s=i * 0.05, fault_cfg=cfg)
        errors.append(err)

    assert errors == [
        CanError.OK,          # step 0: nominal
        CanError.CRC_FAIL,    # step 1: corrupt_crc_at=(1,)
        CanError.DROPPED,     # step 2: (2+1) % 3 == 0
        CanError.ALIVE_STALL, # step 3: freeze_at=(3,)
        CanError.OK,          # step 4: nominal
    ]
    assert state.crc_err_count == 1
    assert state.drop_count == 1
    assert state.alive_stall_count == 1
    assert state.dtc_mask & DTC_CRC_FAIL
    assert state.dtc_mask & DTC_DROPPED
    assert state.dtc_mask & DTC_ALIVE_STALL
    assert state.healthy is False
    assert abs(state.latency_ms - 12.0) < 1e-6


def test_can_diag_dict_json_safe() -> None:
    bus = VirtualCanBus(fault_cfg=CanFaultConfig(latency_s=0.005))
    bus.step(VehStateFrame(10.0, 0.0, 0.0, 0.0, 0), t_s=0.0)
    diag = can_diag_dict(bus.state)
    encoded = json.dumps(diag)
    parsed = json.loads(encoded)
    assert parsed["healthy"] is True
    assert parsed["last_error"] == "OK"
    assert abs(parsed["latency_ms"] - 5.0) < 1e-6
    assert parsed["alive_cnt"] == 0


def test_stale_recovery_clear_dtc_and_non_monotonic_guard() -> None:
    cfg = CanFaultConfig(stale_timeout_s=0.15)
    state = CanBusState()
    state, _, err0 = bus_step(state, AdasCmdFrame(0.0, 0.0, False, 1, 0), t_s=1.0, fault_cfg=cfg)
    assert err0 == CanError.OK

    # Timeout gap -> STALE, but advances last_rx_t_s so bus does not deadlock
    state, rx1, err1 = bus_step(state, AdasCmdFrame(0.0, 0.0, False, 1, 1), t_s=1.5, fault_cfg=cfg)
    assert err1 == CanError.STALE and rx1 is None
    assert state.dtc_mask & DTC_STALE
    assert state.healthy is False

    # Subsequent frame within stale_timeout_s decodes OK (no permanent lockup)
    state, rx2, err2 = bus_step(state, AdasCmdFrame(0.0, 0.0, False, 1, 2), t_s=1.55, fault_cfg=cfg)
    assert err2 == CanError.OK and rx2 is not None
    assert state.healthy is False  # DTC still latched until cleared

    # Operator/ECU reset clears DTC and restores healthy=True
    state = clear_dtc(state)
    assert state.dtc_mask == 0
    assert state.healthy is True
    assert state.last_error == CanError.OK

    # Non-monotonic timestamp is rejected without regressing last_rx_t_s
    state, rx3, err3 = bus_step(state, AdasCmdFrame(0.0, 0.0, False, 1, 3), t_s=1.2, fault_cfg=cfg)
    assert err3 == CanError.STALE and rx3 is None
    assert state.last_rx_t_s == 1.55
    assert state.healthy is False



def test_single_drop_recovers_after_10_good_frames() -> None:
    cfg = CanFaultConfig(drop_every=0, stale_timeout_s=10.0)
    state = CanBusState()
    state, _, _ = bus_step(state, AdasCmdFrame(0.0, 0.0, False, 1, 0), t_s=0.0, fault_cfg=cfg)
    drop_cfg = CanFaultConfig(drop_every=state.step_idx + 1, stale_timeout_s=10.0)
    state, _, err = bus_step(state, AdasCmdFrame(0.0, 0.0, False, 1, 1), t_s=0.05, fault_cfg=drop_cfg)
    assert err == CanError.DROPPED and state.healthy is False
    for i in range(1, 11):
        state, _, err = bus_step(state, AdasCmdFrame(0.0, 0.0, False, 1, (i + 1) % 16), t_s=0.05 + 0.05 * i, fault_cfg=cfg)
        assert err == CanError.OK
        assert state.healthy is (i == 10)
        assert state.dtc_mask & DTC_DROPPED
