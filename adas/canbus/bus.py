"""Deterministic virtual CAN-FD bus state machine and fault injection."""
from __future__ import annotations

from dataclasses import dataclass, replace

from adas.canbus.dbc import (
    CanError,
    CanFrame,
    decode_frame,
    encode_frame,
)

# DTC bitmask flags (PROPOSED)
DTC_NONE = 0x00
DTC_CRC_FAIL = 0x01
DTC_ALIVE_STALL = 0x02
DTC_STALE = 0x04
DTC_DROPPED = 0x08


@dataclass(frozen=True, slots=True)
class CanFaultConfig:
    """Opt-in deterministic fault injection for the virtual CAN-FD bus."""
    drop_every: int = 0
    corrupt_crc_at: tuple[int, ...] = ()
    freeze_at: tuple[int, ...] = ()
    latency_s: float = 0.0
    stale_timeout_s: float = 0.15  # PROPOSED
    recover_after: int = 10  # PROPOSED: good frames before healthy again with a latched DTC


@dataclass(frozen=True, slots=True)
class CanBusState:
    """Immutable state of the virtual CAN-FD bus."""
    step_idx: int = 0
    alive_cnt: int = 0
    last_rx_alive: int | None = None
    last_rx_t_s: float = 0.0
    drop_count: int = 0
    crc_err_count: int = 0
    stale_count: int = 0
    alive_stall_count: int = 0
    dtc_mask: int = DTC_NONE
    last_error: CanError = CanError.OK
    healthy: bool = True
    good_streak: int = 0
    latency_ms: float = 0.0
    bus_load_pct: float = 0.0


def _inject_tx_faults(
    frame: CanFrame,
    step_idx: int,
    last_rx_alive: int | None,
    fault_cfg: CanFaultConfig,
) -> tuple[int, bytes] | None:
    if fault_cfg.drop_every > 0 and (step_idx + 1) % fault_cfg.drop_every == 0:
        return None
    tx_frame = frame
    if step_idx in fault_cfg.freeze_at and last_rx_alive is not None:
        tx_frame = replace(frame, alive_cnt=last_rx_alive)
    can_id, payload = encode_frame(tx_frame)
    if step_idx in fault_cfg.corrupt_crc_at:
        corrupted = bytearray(payload)
        corrupted[-1] ^= 0xFF
        payload = bytes(corrupted)
    return can_id, payload


def _fail_state(
    state: CanBusState,
    err: CanError,
    dtc_bit: int,
    latency_ms: float,
    bus_load_pct: float,
    new_rx_t_s: float | None = None,
) -> CanBusState:
    return replace(
        state,
        step_idx=state.step_idx + 1,
        last_rx_t_s=state.last_rx_t_s if new_rx_t_s is None else new_rx_t_s,
        drop_count=state.drop_count + (1 if err == CanError.DROPPED else 0),
        crc_err_count=state.crc_err_count + (1 if err == CanError.CRC_FAIL else 0),
        stale_count=state.stale_count + (1 if err == CanError.STALE else 0),
        alive_stall_count=state.alive_stall_count + (1 if err == CanError.ALIVE_STALL else 0),
        dtc_mask=state.dtc_mask | dtc_bit,
        last_error=err,
        healthy=False,
        good_streak=0,
        latency_ms=latency_ms,
        bus_load_pct=bus_load_pct,
    )


def clear_dtc(state: CanBusState) -> CanBusState:
    """Clear latched DTC flags and restore healthy bus state."""
    return replace(state, dtc_mask=DTC_NONE, healthy=True, last_error=CanError.OK)


def bus_step(
    state: CanBusState,
    frame: CanFrame,
    t_s: float,
    fault_cfg: CanFaultConfig = CanFaultConfig(),
) -> tuple[CanBusState, CanFrame | None, CanError]:
    """Advance virtual CAN-FD bus by one deterministic TX->RX step."""
    latency_ms = fault_cfg.latency_s * 1000.0
    # Nominal 500k/2M CAN-FD single-frame load estimate at 20 Hz (PROPOSED)
    bus_load_pct = 1.2 if fault_cfg.drop_every != 1 else 0.0

    if state.last_rx_alive is not None:
        if t_s < state.last_rx_t_s:
            return (
                _fail_state(state, CanError.STALE, DTC_STALE, latency_ms, bus_load_pct),
                None,
                CanError.STALE,
            )
        if (t_s - state.last_rx_t_s) > fault_cfg.stale_timeout_s:
            return (
                _fail_state(state, CanError.STALE, DTC_STALE, latency_ms, bus_load_pct, new_rx_t_s=t_s),
                None,
                CanError.STALE,
            )

    tx = _inject_tx_faults(frame, state.step_idx, state.last_rx_alive, fault_cfg)
    if tx is None:
        return _fail_state(state, CanError.DROPPED, DTC_DROPPED, latency_ms, 0.0), None, CanError.DROPPED

    can_id, payload = tx
    rx_frame, err = decode_frame(can_id, payload)
    if rx_frame is None:
        return _fail_state(state, err, DTC_CRC_FAIL, latency_ms, bus_load_pct), None, err

    if state.last_rx_alive is not None and rx_frame.alive_cnt == state.last_rx_alive:
        return (
            _fail_state(state, CanError.ALIVE_STALL, DTC_ALIVE_STALL, latency_ms, bus_load_pct),
            None,
            CanError.ALIVE_STALL,
        )

    streak = state.good_streak + 1
    next_state = replace(
        state,
        step_idx=state.step_idx + 1,
        alive_cnt=rx_frame.alive_cnt,
        last_rx_alive=rx_frame.alive_cnt,
        last_rx_t_s=t_s,
        last_error=CanError.OK,
        good_streak=streak,
        healthy=streak >= fault_cfg.recover_after or state.dtc_mask == DTC_NONE,
        latency_ms=latency_ms,
        bus_load_pct=bus_load_pct,
    )
    return next_state, rx_frame, CanError.OK


class VirtualCanBus:
    """Thin stateful wrapper around pure `bus_step` for caller convenience."""

    def __init__(self, fault_cfg: CanFaultConfig = CanFaultConfig()) -> None:
        self.fault_cfg = fault_cfg
        self.state = CanBusState()

    def step(self, frame: CanFrame, t_s: float) -> tuple[CanFrame | None, CanError]:
        self.state, rx_frame, err = bus_step(self.state, frame, t_s, self.fault_cfg)
        return rx_frame, err


def can_diag_dict(state: CanBusState) -> dict[str, int | float | bool | str]:
    """Return JSON-safe CAN-FD diagnostic summary for live telemetry."""
    return {
        "step_idx": state.step_idx,
        "alive_cnt": state.alive_cnt,
        "drop_count": state.drop_count,
        "crc_err_count": state.crc_err_count,
        "stale_count": state.stale_count,
        "alive_stall_count": state.alive_stall_count,
        "dtc_mask": state.dtc_mask,
        "last_error": state.last_error.value,
        "healthy": state.healthy,
        "latency_ms": state.latency_ms,
        "bus_load_pct": state.bus_load_pct,
    }
