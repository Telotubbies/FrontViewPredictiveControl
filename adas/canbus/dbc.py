"""DBC-style CAN-FD frame definitions, SAE J1850 CRC-8, and pure encode/decode."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import Enum

CAN_ID_ADAS_CMD = 0x101
CAN_ID_VEH_STATE = 0x102
CAN_ID_ECU_DIAG = 0x103

_FMT_ADAS_CMD = ">ffBBB"
_FMT_VEH_STATE = ">ffffB"
_FMT_ECU_DIAG = ">fHHHIB"


class CanError(str, Enum):
    OK = "OK"
    CRC_FAIL = "CRC_FAIL"
    ALIVE_STALL = "ALIVE_STALL"
    STALE = "STALE"
    DROPPED = "DROPPED"


@dataclass(frozen=True, slots=True)
class AdasCmdFrame:
    """ADAS_CMD (0x101): lateral/longitudinal command and AEB state."""
    delta_rad: float
    accel_mps2: float
    aeb_active: bool
    state_code: int
    alive_cnt: int
    crc8: int = 0


@dataclass(frozen=True, slots=True)
class VehStateFrame:
    """VEH_STATE (0x102): measured vehicle kinematics feedback."""
    v_mps: float
    yaw_rate: float
    delta_meas: float
    a_meas: float
    alive_cnt: int
    crc8: int = 0


@dataclass(frozen=True, slots=True)
class EcuDiagFrame:
    """ECU_DIAG (0x103): CAN-FD bus health and diagnostic counters."""
    bus_load_pct: float
    drop_count: int
    crc_err_count: int
    stale_count: int
    dtc_mask: int
    alive_cnt: int
    crc8: int = 0


CanFrame = AdasCmdFrame | VehStateFrame | EcuDiagFrame


def _crc8_byte(crc: int) -> int:
    for _ in range(8):
        crc = ((crc << 1) ^ 0x1D) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


_CRC8_TABLE = bytes(_crc8_byte(i) for i in range(256))   # 8x fewer Python ops per byte


def crc8(data: bytes) -> int:
    """SAE J1850 CRC-8 (poly 0x1D, init 0xFF, xorout 0xFF)."""
    crc = 0xFF
    for byte in data:
        crc = _CRC8_TABLE[crc ^ byte]
    return crc ^ 0xFF


def _pack_with_crc(fmt: str, *values: object) -> bytes:
    body = struct.pack(fmt, *values)
    return body + bytes([crc8(body)])


def _unpack_with_crc(fmt: str, payload: bytes) -> tuple[tuple[object, ...] | None, CanError]:
    expected_len = struct.calcsize(fmt) + 1
    if len(payload) != expected_len:
        return None, CanError.CRC_FAIL
    body, rx_crc = payload[:-1], payload[-1]
    if crc8(body) != rx_crc:
        return None, CanError.CRC_FAIL
    return struct.unpack(fmt, body), CanError.OK


def encode_adas_cmd(frame: AdasCmdFrame) -> bytes:
    """Encode AdasCmdFrame (0x101) to 12-byte CAN-FD payload with CRC-8."""
    return _pack_with_crc(
        _FMT_ADAS_CMD,
        float(frame.delta_rad),
        float(frame.accel_mps2),
        1 if frame.aeb_active else 0,
        frame.state_code & 0xFF,
        frame.alive_cnt & 0x0F,
    )


def decode_adas_cmd(payload: bytes) -> tuple[AdasCmdFrame | None, CanError]:
    """Decode 12-byte CAN-FD payload to AdasCmdFrame, validating CRC-8."""
    vals, err = _unpack_with_crc(_FMT_ADAS_CMD, payload)
    if vals is None:
        return None, err
    delta_rad, accel_mps2, aeb_byte, state_code, alive_cnt = vals
    return (
        AdasCmdFrame(
            delta_rad=float(delta_rad),
            accel_mps2=float(accel_mps2),
            aeb_active=bool(aeb_byte),
            state_code=int(state_code),
            alive_cnt=int(alive_cnt) & 0x0F,
            crc8=payload[-1],
        ),
        CanError.OK,
    )


def encode_veh_state(frame: VehStateFrame) -> bytes:
    """Encode VehStateFrame (0x102) to 18-byte CAN-FD payload with CRC-8."""
    return _pack_with_crc(
        _FMT_VEH_STATE,
        float(frame.v_mps),
        float(frame.yaw_rate),
        float(frame.delta_meas),
        float(frame.a_meas),
        frame.alive_cnt & 0x0F,
    )


def decode_veh_state(payload: bytes) -> tuple[VehStateFrame | None, CanError]:
    """Decode 18-byte CAN-FD payload to VehStateFrame, validating CRC-8."""
    vals, err = _unpack_with_crc(_FMT_VEH_STATE, payload)
    if vals is None:
        return None, err
    v_mps, yaw_rate, delta_meas, a_meas, alive_cnt = vals
    return (
        VehStateFrame(
            v_mps=float(v_mps),
            yaw_rate=float(yaw_rate),
            delta_meas=float(delta_meas),
            a_meas=float(a_meas),
            alive_cnt=int(alive_cnt) & 0x0F,
            crc8=payload[-1],
        ),
        CanError.OK,
    )


def encode_ecu_diag(frame: EcuDiagFrame) -> bytes:
    """Encode EcuDiagFrame (0x103) to 16-byte CAN-FD payload with CRC-8."""
    return _pack_with_crc(
        _FMT_ECU_DIAG,
        float(frame.bus_load_pct),
        frame.drop_count & 0xFFFF,
        frame.crc_err_count & 0xFFFF,
        frame.stale_count & 0xFFFF,
        frame.dtc_mask & 0xFFFFFFFF,
        frame.alive_cnt & 0x0F,
    )


def decode_ecu_diag(payload: bytes) -> tuple[EcuDiagFrame | None, CanError]:
    """Decode 16-byte CAN-FD payload to EcuDiagFrame, validating CRC-8."""
    vals, err = _unpack_with_crc(_FMT_ECU_DIAG, payload)
    if vals is None:
        return None, err
    bus_load_pct, drop_cnt, crc_cnt, stale_cnt, dtc_mask, alive_cnt = vals
    return (
        EcuDiagFrame(
            bus_load_pct=float(bus_load_pct),
            drop_count=int(drop_cnt),
            crc_err_count=int(crc_cnt),
            stale_count=int(stale_cnt),
            dtc_mask=int(dtc_mask),
            alive_cnt=int(alive_cnt) & 0x0F,
            crc8=payload[-1],
        ),
        CanError.OK,
    )


def encode_frame(frame: CanFrame) -> tuple[int, bytes]:
    """Encode any DBC frame dataclass to (can_id, payload)."""
    if isinstance(frame, AdasCmdFrame):
        return CAN_ID_ADAS_CMD, encode_adas_cmd(frame)
    if isinstance(frame, VehStateFrame):
        return CAN_ID_VEH_STATE, encode_veh_state(frame)
    return CAN_ID_ECU_DIAG, encode_ecu_diag(frame)


def decode_frame(can_id: int, payload: bytes) -> tuple[CanFrame | None, CanError]:
    """Decode a CAN-FD payload by CAN ID."""
    if can_id == CAN_ID_ADAS_CMD:
        return decode_adas_cmd(payload)
    if can_id == CAN_ID_VEH_STATE:
        return decode_veh_state(payload)
    if can_id == CAN_ID_ECU_DIAG:
        return decode_ecu_diag(payload)
    return None, CanError.DROPPED
