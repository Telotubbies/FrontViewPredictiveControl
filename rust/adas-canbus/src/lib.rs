//! CAN-FD DBC frame packing/unpacking, SAE J1850 CRC-8, and virtual bus fault injection.
//!
//! Direct Rust 2021 port of `adas/canbus/dbc.py` and `adas/canbus/bus.py`.
//!
//! Wire formats (big-endian IEEE-754 floats, matching Python `struct` formats):
//! - `ADAS_CMD` (`0x101`, 12 bytes): `>ffBBB` + CRC-8
//! - `VEH_STATE` (`0x102`, 18 bytes): `>ffffB` + CRC-8
//! - `ECU_DIAG` (`0x103`, 16 bytes): `>fHHHIB` + CRC-8

use std::fmt;

/// CAN ID for `ADAS_CMD` (lateral/longitudinal command and AEB state).
pub const CAN_ID_ADAS_CMD: u32 = 0x101;
/// CAN ID for `VEH_STATE` (measured vehicle kinematics feedback).
pub const CAN_ID_VEH_STATE: u32 = 0x102;
/// CAN ID for `ECU_DIAG` (CAN-FD bus health and diagnostic counters).
pub const CAN_ID_ECU_DIAG: u32 = 0x103;

/// Encoded payload length for `ADAS_CMD` including trailing CRC-8 byte.
pub const ADAS_CMD_LEN: usize = 12;
/// Encoded payload length for `VEH_STATE` including trailing CRC-8 byte.
pub const VEH_STATE_LEN: usize = 18;
/// Encoded payload length for `ECU_DIAG` including trailing CRC-8 byte.
pub const ECU_DIAG_LEN: usize = 16;

/// SAE J1850 CRC-8 generator polynomial (`x^8 + x^4 + x^3 + x^2 + 1`).
pub const CRC8_POLY: u8 = 0x1D;
/// SAE J1850 CRC-8 initial remainder.
pub const CRC8_INIT: u8 = 0xFF;
/// SAE J1850 CRC-8 final XOR mask.
pub const CRC8_XOROUT: u8 = 0xFF;

/// DTC bitmask: no fault latched.
pub const DTC_NONE: u32 = 0x00;
/// DTC bitmask: CRC-8 or length validation failure.
pub const DTC_CRC_FAIL: u32 = 0x01;
/// DTC bitmask: 4-bit alive counter failed to advance.
pub const DTC_ALIVE_STALL: u32 = 0x02;
/// DTC bitmask: frame timestamp exceeded `stale_timeout_s` or moved backwards.
pub const DTC_STALE: u32 = 0x04;
/// DTC bitmask: frame dropped on bus or unknown CAN ID.
pub const DTC_DROPPED: u32 = 0x08;

const fn crc8_byte(mut crc: u8) -> u8 {
    let mut bit = 0;
    while bit < 8 {
        crc = if (crc & 0x80) != 0 {
            (crc << 1) ^ CRC8_POLY
        } else {
            crc << 1
        };
        bit += 1;
    }
    crc
}

const fn build_crc8_table() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = crc8_byte(i as u8);
        i += 1;
    }
    table
}

const CRC8_TABLE: [u8; 256] = build_crc8_table();

/// Compute SAE J1850 CRC-8 (poly `0x1D`, init `0xFF`, xorout `0xFF`).
#[must_use]
pub fn crc8(data: &[u8]) -> u8 {
    let mut crc = CRC8_INIT;
    for &byte in data {
        crc = CRC8_TABLE[(crc ^ byte) as usize];
    }
    crc ^ CRC8_XOROUT
}

/// CAN-FD receive/decode status matching Python `CanError`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CanError {
    /// Frame valid and accepted.
    #[default]
    Ok,
    /// Payload length mismatch or CRC-8 checksum mismatch.
    CrcFail,
    /// Received alive counter repeated the previous frame's counter.
    AliveStall,
    /// Timestamp gap exceeded `stale_timeout_s` or regressed monotonically.
    Stale,
    /// Frame was dropped by the bus or carried an unknown CAN ID.
    Dropped,
}

impl CanError {
    /// Canonical uppercase status string matching Python `CanError.value`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            CanError::Ok => "OK",
            CanError::CrcFail => "CRC_FAIL",
            CanError::AliveStall => "ALIVE_STALL",
            CanError::Stale => "STALE",
            CanError::Dropped => "DROPPED",
        }
    }
}

impl fmt::Display for CanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for CanError {}

/// `ADAS_CMD` (`0x101`): lateral/longitudinal command and AEB state.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct AdasCmdFrame {
    /// Road-wheel steering command `[rad]`.
    pub delta_rad: f32,
    /// Longitudinal acceleration command `[m/s^2]`.
    pub accel_mps2: f32,
    /// Whether AEB is active.
    pub aeb_active: bool,
    /// Supervisor state code (`0..=7`).
    pub state_code: u8,
    /// 4-bit rolling alive counter (`0..=15`).
    pub alive_cnt: u8,
    /// Wire CRC-8 checksum byte (populated on decode).
    pub crc8: u8,
}

/// `VEH_STATE` (`0x102`): measured vehicle kinematics feedback.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct VehStateFrame {
    /// Measured longitudinal speed `[m/s]`.
    pub v_mps: f32,
    /// Measured yaw rate `[rad/s]`.
    pub yaw_rate: f32,
    /// Measured road-wheel steering angle `[rad]`.
    pub delta_meas: f32,
    /// Measured longitudinal acceleration `[m/s^2]`.
    pub a_meas: f32,
    /// 4-bit rolling alive counter (`0..=15`).
    pub alive_cnt: u8,
    /// Wire CRC-8 checksum byte (populated on decode).
    pub crc8: u8,
}

/// `ECU_DIAG` (`0x103`): CAN-FD bus health and diagnostic counters.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct EcuDiagFrame {
    /// Estimated CAN-FD bus load `[%]`.
    pub bus_load_pct: f32,
    /// Dropped frame counter.
    pub drop_count: u16,
    /// CRC-8 failure counter.
    pub crc_err_count: u16,
    /// Stale timestamp counter.
    pub stale_count: u16,
    /// Latched DTC bitmask (`DTC_*`).
    pub dtc_mask: u32,
    /// 4-bit rolling alive counter (`0..=15`).
    pub alive_cnt: u8,
    /// Wire CRC-8 checksum byte (populated on decode).
    pub crc8: u8,
}

/// Unified sum type for all DBC frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CanFrame {
    /// `ADAS_CMD` (`0x101`).
    AdasCmd(AdasCmdFrame),
    /// `VEH_STATE` (`0x102`).
    VehState(VehStateFrame),
    /// `ECU_DIAG` (`0x103`).
    EcuDiag(EcuDiagFrame),
}

impl CanFrame {
    /// Return the DBC CAN identifier for this frame.
    #[must_use]
    pub const fn can_id(&self) -> u32 {
        match self {
            CanFrame::AdasCmd(_) => CAN_ID_ADAS_CMD,
            CanFrame::VehState(_) => CAN_ID_VEH_STATE,
            CanFrame::EcuDiag(_) => CAN_ID_ECU_DIAG,
        }
    }

    /// Return the 4-bit alive counter carried by this frame.
    #[must_use]
    pub const fn alive_cnt(&self) -> u8 {
        match self {
            CanFrame::AdasCmd(f) => f.alive_cnt,
            CanFrame::VehState(f) => f.alive_cnt,
            CanFrame::EcuDiag(f) => f.alive_cnt,
        }
    }

    /// Return a copy of this frame with `alive_cnt` replaced (used by fault injection).
    #[must_use]
    pub const fn with_alive_cnt(self, alive_cnt: u8) -> Self {
        match self {
            CanFrame::AdasCmd(mut f) => {
                f.alive_cnt = alive_cnt;
                CanFrame::AdasCmd(f)
            }
            CanFrame::VehState(mut f) => {
                f.alive_cnt = alive_cnt;
                CanFrame::VehState(f)
            }
            CanFrame::EcuDiag(mut f) => {
                f.alive_cnt = alive_cnt;
                CanFrame::EcuDiag(f)
            }
        }
    }
}

fn read_be_f32(bytes: &[u8]) -> f32 {
    f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn read_be_u16(bytes: &[u8]) -> u16 {
    u16::from_be_bytes([bytes[0], bytes[1]])
}

fn read_be_u32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Encode [`AdasCmdFrame`] (`0x101`) to a 12-byte big-endian CAN-FD payload with trailing CRC-8.
#[must_use]
pub fn encode_adas_cmd(frame: &AdasCmdFrame) -> [u8; ADAS_CMD_LEN] {
    let mut buf = [0u8; ADAS_CMD_LEN];
    buf[0..4].copy_from_slice(&frame.delta_rad.to_be_bytes());
    buf[4..8].copy_from_slice(&frame.accel_mps2.to_be_bytes());
    buf[8] = u8::from(frame.aeb_active);
    buf[9] = frame.state_code;
    buf[10] = frame.alive_cnt & 0x0F;
    buf[11] = crc8(&buf[..11]);
    buf
}

/// Decode a 12-byte CAN-FD payload into [`AdasCmdFrame`], validating length and CRC-8.
pub fn decode_adas_cmd(payload: &[u8]) -> Result<AdasCmdFrame, CanError> {
    if payload.len() != ADAS_CMD_LEN {
        return Err(CanError::CrcFail);
    }
    let rx_crc = payload[11];
    if crc8(&payload[..11]) != rx_crc {
        return Err(CanError::CrcFail);
    }
    Ok(AdasCmdFrame {
        delta_rad: read_be_f32(&payload[0..4]),
        accel_mps2: read_be_f32(&payload[4..8]),
        aeb_active: payload[8] != 0,
        state_code: payload[9],
        alive_cnt: payload[10] & 0x0F,
        crc8: rx_crc,
    })
}

/// Encode [`VehStateFrame`] (`0x102`) to an 18-byte big-endian CAN-FD payload with trailing CRC-8.
#[must_use]
pub fn encode_veh_state(frame: &VehStateFrame) -> [u8; VEH_STATE_LEN] {
    let mut buf = [0u8; VEH_STATE_LEN];
    buf[0..4].copy_from_slice(&frame.v_mps.to_be_bytes());
    buf[4..8].copy_from_slice(&frame.yaw_rate.to_be_bytes());
    buf[8..12].copy_from_slice(&frame.delta_meas.to_be_bytes());
    buf[12..16].copy_from_slice(&frame.a_meas.to_be_bytes());
    buf[16] = frame.alive_cnt & 0x0F;
    buf[17] = crc8(&buf[..17]);
    buf
}

/// Decode an 18-byte CAN-FD payload into [`VehStateFrame`], validating length and CRC-8.
pub fn decode_veh_state(payload: &[u8]) -> Result<VehStateFrame, CanError> {
    if payload.len() != VEH_STATE_LEN {
        return Err(CanError::CrcFail);
    }
    let rx_crc = payload[17];
    if crc8(&payload[..17]) != rx_crc {
        return Err(CanError::CrcFail);
    }
    Ok(VehStateFrame {
        v_mps: read_be_f32(&payload[0..4]),
        yaw_rate: read_be_f32(&payload[4..8]),
        delta_meas: read_be_f32(&payload[8..12]),
        a_meas: read_be_f32(&payload[12..16]),
        alive_cnt: payload[16] & 0x0F,
        crc8: rx_crc,
    })
}

/// Encode [`EcuDiagFrame`] (`0x103`) to a 16-byte big-endian CAN-FD payload with trailing CRC-8.
#[must_use]
pub fn encode_ecu_diag(frame: &EcuDiagFrame) -> [u8; ECU_DIAG_LEN] {
    let mut buf = [0u8; ECU_DIAG_LEN];
    buf[0..4].copy_from_slice(&frame.bus_load_pct.to_be_bytes());
    buf[4..6].copy_from_slice(&frame.drop_count.to_be_bytes());
    buf[6..8].copy_from_slice(&frame.crc_err_count.to_be_bytes());
    buf[8..10].copy_from_slice(&frame.stale_count.to_be_bytes());
    buf[10..14].copy_from_slice(&frame.dtc_mask.to_be_bytes());
    buf[14] = frame.alive_cnt & 0x0F;
    buf[15] = crc8(&buf[..15]);
    buf
}

/// Decode a 16-byte CAN-FD payload into [`EcuDiagFrame`], validating length and CRC-8.
pub fn decode_ecu_diag(payload: &[u8]) -> Result<EcuDiagFrame, CanError> {
    if payload.len() != ECU_DIAG_LEN {
        return Err(CanError::CrcFail);
    }
    let rx_crc = payload[15];
    if crc8(&payload[..15]) != rx_crc {
        return Err(CanError::CrcFail);
    }
    Ok(EcuDiagFrame {
        bus_load_pct: read_be_f32(&payload[0..4]),
        drop_count: read_be_u16(&payload[4..6]),
        crc_err_count: read_be_u16(&payload[6..8]),
        stale_count: read_be_u16(&payload[8..10]),
        dtc_mask: read_be_u32(&payload[10..14]),
        alive_cnt: payload[14] & 0x0F,
        crc8: rx_crc,
    })
}

/// Encode any [`CanFrame`] to `(can_id, payload)`.
#[must_use]
pub fn encode_frame(frame: &CanFrame) -> (u32, Vec<u8>) {
    match frame {
        CanFrame::AdasCmd(f) => (CAN_ID_ADAS_CMD, encode_adas_cmd(f).to_vec()),
        CanFrame::VehState(f) => (CAN_ID_VEH_STATE, encode_veh_state(f).to_vec()),
        CanFrame::EcuDiag(f) => (CAN_ID_ECU_DIAG, encode_ecu_diag(f).to_vec()),
    }
}

/// Decode a CAN-FD payload by CAN ID.
pub fn decode_frame(can_id: u32, payload: &[u8]) -> Result<CanFrame, CanError> {
    match can_id {
        CAN_ID_ADAS_CMD => decode_adas_cmd(payload).map(CanFrame::AdasCmd),
        CAN_ID_VEH_STATE => decode_veh_state(payload).map(CanFrame::VehState),
        CAN_ID_ECU_DIAG => decode_ecu_diag(payload).map(CanFrame::EcuDiag),
        _ => Err(CanError::Dropped),
    }
}

/// Opt-in deterministic fault injection configuration for the virtual CAN-FD bus.
#[derive(Debug, Clone, PartialEq)]
pub struct CanFaultConfig {
    /// Drop every N-th frame (`(step_idx + 1) % drop_every == 0`); `0` disables drops.
    pub drop_every: u64,
    /// Step indices at which the trailing CRC-8 byte is XOR-corrupted with `0xFF`.
    pub corrupt_crc_at: Vec<u64>,
    /// Step indices at which the alive counter is frozen to `last_rx_alive`.
    pub freeze_at: Vec<u64>,
    /// Simulated bus latency `[s]`.
    pub latency_s: f64,
    /// Maximum allowed inter-frame timestamp gap `[s]`.
    pub stale_timeout_s: f64,
    /// Consecutive good frames required to restore `healthy = true` while a DTC is latched.
    pub recover_after: u64,
}

impl Default for CanFaultConfig {
    fn default() -> Self {
        Self {
            drop_every: 0,
            corrupt_crc_at: Vec::new(),
            freeze_at: Vec::new(),
            latency_s: 0.0,
            stale_timeout_s: 0.15,
            recover_after: 10,
        }
    }
}

/// Immutable diagnostic and sequence state of the virtual CAN-FD bus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanBusState {
    /// Total TX->RX steps executed.
    pub step_idx: u64,
    /// Latest accepted 4-bit alive counter.
    pub alive_cnt: u8,
    /// Previous accepted alive counter, if any frame has been received.
    pub last_rx_alive: Option<u8>,
    /// Timestamp of the latest received frame `[s]`.
    pub last_rx_t_s: f64,
    /// Cumulative dropped frame count (fault injection or unknown CAN ID).
    pub drop_count: u64,
    /// Cumulative CRC-8 error count.
    pub crc_err_count: u64,
    /// Cumulative stale/non-monotonic timestamp count.
    pub stale_count: u64,
    /// Cumulative alive-counter stall count.
    pub alive_stall_count: u64,
    /// Latched DTC bitmask (`DTC_*`).
    pub dtc_mask: u32,
    /// Result status of the most recent step.
    pub last_error: CanError,
    /// Whether the bus is currently healthy.
    pub healthy: bool,
    /// Consecutive valid frames since the last fault.
    pub good_streak: u64,
    /// Configured bus latency `[ms]`.
    pub latency_ms: f64,
    /// Estimated CAN-FD bus load `[%]`.
    pub bus_load_pct: f64,
}

impl Default for CanBusState {
    fn default() -> Self {
        Self {
            step_idx: 0,
            alive_cnt: 0,
            last_rx_alive: None,
            last_rx_t_s: 0.0,
            drop_count: 0,
            crc_err_count: 0,
            stale_count: 0,
            alive_stall_count: 0,
            dtc_mask: DTC_NONE,
            last_error: CanError::Ok,
            healthy: true,
            good_streak: 0,
            latency_ms: 0.0,
            bus_load_pct: 0.0,
        }
    }
}

fn inject_tx_faults(
    frame: &CanFrame,
    step_idx: u64,
    last_rx_alive: Option<u8>,
    fault_cfg: &CanFaultConfig,
) -> Option<(u32, Vec<u8>)> {
    if fault_cfg.drop_every > 0 && (step_idx + 1) % fault_cfg.drop_every == 0 {
        return None;
    }
    let tx_frame = match last_rx_alive {
        Some(prev) if fault_cfg.freeze_at.contains(&step_idx) => frame.with_alive_cnt(prev),
        _ => *frame,
    };
    let (can_id, mut payload) = encode_frame(&tx_frame);
    if let Some(last) = payload
        .last_mut()
        .filter(|_| fault_cfg.corrupt_crc_at.contains(&step_idx))
    {
        *last ^= 0xFF;
    }
    Some((can_id, payload))
}

fn fail_state(
    state: &CanBusState,
    err: CanError,
    dtc_bit: u32,
    latency_ms: f64,
    bus_load_pct: f64,
    new_rx_t_s: Option<f64>,
) -> CanBusState {
    CanBusState {
        step_idx: state.step_idx + 1,
        alive_cnt: state.alive_cnt,
        last_rx_alive: state.last_rx_alive,
        last_rx_t_s: new_rx_t_s.unwrap_or(state.last_rx_t_s),
        drop_count: state.drop_count + u64::from(err == CanError::Dropped),
        crc_err_count: state.crc_err_count + u64::from(err == CanError::CrcFail),
        stale_count: state.stale_count + u64::from(err == CanError::Stale),
        alive_stall_count: state.alive_stall_count + u64::from(err == CanError::AliveStall),
        dtc_mask: state.dtc_mask | dtc_bit,
        last_error: err,
        healthy: false,
        good_streak: 0,
        latency_ms,
        bus_load_pct,
    }
}

/// Clear latched DTC flags and restore healthy bus state (`adas/canbus/bus.py::clear_dtc`).
#[must_use]
pub fn clear_dtc(state: &CanBusState) -> CanBusState {
    CanBusState {
        dtc_mask: DTC_NONE,
        healthy: true,
        last_error: CanError::Ok,
        ..*state
    }
}

/// Advance the virtual CAN-FD bus by one deterministic TX->RX step (`adas/canbus/bus.py`).
#[must_use]
pub fn bus_step(
    state: &CanBusState,
    frame: &CanFrame,
    t_s: f64,
    fault_cfg: &CanFaultConfig,
) -> (CanBusState, Result<CanFrame, CanError>) {
    let latency_ms = fault_cfg.latency_s * 1000.0;
    let bus_load_pct = if fault_cfg.drop_every != 1 { 1.2 } else { 0.0 };

    if state.last_rx_alive.is_some() {
        if t_s < state.last_rx_t_s {
            return (
                fail_state(
                    state,
                    CanError::Stale,
                    DTC_STALE,
                    latency_ms,
                    bus_load_pct,
                    None,
                ),
                Err(CanError::Stale),
            );
        }
        if (t_s - state.last_rx_t_s) > fault_cfg.stale_timeout_s {
            return (
                fail_state(
                    state,
                    CanError::Stale,
                    DTC_STALE,
                    latency_ms,
                    bus_load_pct,
                    Some(t_s),
                ),
                Err(CanError::Stale),
            );
        }
    }

    let Some((can_id, payload)) =
        inject_tx_faults(frame, state.step_idx, state.last_rx_alive, fault_cfg)
    else {
        return (
            fail_state(state, CanError::Dropped, DTC_DROPPED, latency_ms, 0.0, None),
            Err(CanError::Dropped),
        );
    };

    let rx_frame = match decode_frame(can_id, &payload) {
        Ok(f) => f,
        Err(err) => {
            return (
                fail_state(state, err, DTC_CRC_FAIL, latency_ms, bus_load_pct, None),
                Err(err),
            );
        }
    };

    if state.last_rx_alive == Some(rx_frame.alive_cnt()) {
        return (
            fail_state(
                state,
                CanError::AliveStall,
                DTC_ALIVE_STALL,
                latency_ms,
                bus_load_pct,
                None,
            ),
            Err(CanError::AliveStall),
        );
    }

    let streak = state.good_streak + 1;
    let next_state = CanBusState {
        step_idx: state.step_idx + 1,
        alive_cnt: rx_frame.alive_cnt(),
        last_rx_alive: Some(rx_frame.alive_cnt()),
        last_rx_t_s: t_s,
        last_error: CanError::Ok,
        good_streak: streak,
        healthy: streak >= fault_cfg.recover_after || state.dtc_mask == DTC_NONE,
        latency_ms,
        bus_load_pct,
        ..*state
    };
    (next_state, Ok(rx_frame))
}

/// Thin stateful wrapper around pure [`bus_step`].
#[derive(Debug, Default, Clone)]
pub struct VirtualCanBus {
    fault_cfg: CanFaultConfig,
    state: CanBusState,
}

impl VirtualCanBus {
    /// Construct a new virtual CAN-FD bus with the supplied fault configuration.
    #[must_use]
    pub fn new(fault_cfg: CanFaultConfig) -> Self {
        Self {
            fault_cfg,
            state: CanBusState::default(),
        }
    }

    /// Execute one deterministic TX->RX step and update internal state.
    pub fn step(&mut self, frame: &CanFrame, t_s: f64) -> Result<CanFrame, CanError> {
        let (next_state, result) = bus_step(&self.state, frame, t_s, &self.fault_cfg);
        self.state = next_state;
        result
    }

    /// Borrow the current [`CanBusState`].
    #[must_use]
    pub const fn state(&self) -> &CanBusState {
        &self.state
    }

    /// Clear latched DTCs and mark the bus healthy.
    pub fn clear_dtc(&mut self) {
        self.state = clear_dtc(&self.state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc8_matches_sae_j1850_standard_and_python_vectors() {
        assert_eq!(crc8(b""), 0x00);
        assert_eq!(crc8(b"123456789"), 0x4B);
        assert_eq!(crc8(&[0x00, 0x00, 0x00, 0x00]), 0x59);
    }

    #[test]
    fn wire_encodings_match_python_dbc_byte_for_byte() {
        // Golden vectors verified against adas/canbus/dbc.py
        let cmd = AdasCmdFrame {
            delta_rad: 0.125,
            accel_mps2: -2.5,
            aeb_active: true,
            state_code: 3,
            alive_cnt: 7,
            crc8: 0,
        };
        let cmd_bytes = encode_adas_cmd(&cmd);
        assert_eq!(
            cmd_bytes,
            [0x3E, 0x00, 0x00, 0x00, 0xC0, 0x20, 0x00, 0x00, 0x01, 0x03, 0x07, 0xCD]
        );
        let decoded_cmd = decode_adas_cmd(&cmd_bytes).expect("valid ADAS_CMD");
        assert!((decoded_cmd.delta_rad - 0.125).abs() < 1e-6);
        assert!((decoded_cmd.accel_mps2 - (-2.5)).abs() < 1e-6);
        assert!(decoded_cmd.aeb_active);
        assert_eq!(decoded_cmd.state_code, 3);
        assert_eq!(decoded_cmd.alive_cnt, 7);
        assert_eq!(decoded_cmd.crc8, 0xCD);

        let veh = VehStateFrame {
            v_mps: 15.25,
            yaw_rate: -0.08,
            delta_meas: 0.05,
            a_meas: 0.75,
            alive_cnt: 15,
            crc8: 0,
        };
        let veh_bytes = encode_veh_state(&veh);
        assert_eq!(
            veh_bytes,
            [
                0x41, 0x74, 0x00, 0x00, 0xBD, 0xA3, 0xD7, 0x0A, 0x3D, 0x4C, 0xCC, 0xCD, 0x3F, 0x40,
                0x00, 0x00, 0x0F, 0xA1
            ]
        );
        let decoded_veh = decode_veh_state(&veh_bytes).expect("valid VEH_STATE");
        assert!((decoded_veh.v_mps - 15.25).abs() < 1e-5);
        assert!((decoded_veh.yaw_rate - (-0.08)).abs() < 1e-6);
        assert!((decoded_veh.delta_meas - 0.05).abs() < 1e-6);
        assert!((decoded_veh.a_meas - 0.75).abs() < 1e-6);
        assert_eq!(decoded_veh.alive_cnt, 15);
        assert_eq!(decoded_veh.crc8, 0xA1);

        let diag = EcuDiagFrame {
            bus_load_pct: 32.5,
            drop_count: 1,
            crc_err_count: 2,
            stale_count: 3,
            dtc_mask: DTC_CRC_FAIL | DTC_STALE,
            alive_cnt: 9,
            crc8: 0,
        };
        let diag_bytes = encode_ecu_diag(&diag);
        assert_eq!(
            diag_bytes,
            [
                0x42, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x00, 0x05,
                0x09, 0x87
            ]
        );
        let decoded_diag = decode_ecu_diag(&diag_bytes).expect("valid ECU_DIAG");
        assert!((decoded_diag.bus_load_pct - 32.5).abs() < 1e-5);
        assert_eq!(decoded_diag.drop_count, 1);
        assert_eq!(decoded_diag.crc_err_count, 2);
        assert_eq!(decoded_diag.stale_count, 3);
        assert_eq!(decoded_diag.dtc_mask, DTC_CRC_FAIL | DTC_STALE);
        assert_eq!(decoded_diag.alive_cnt, 9);
        assert_eq!(decoded_diag.crc8, 0x87);
    }

    #[test]
    fn crc_corruption_bad_length_and_unknown_id_rejected() {
        let mut payload = encode_adas_cmd(&AdasCmdFrame {
            delta_rad: 0.1,
            accel_mps2: 0.2,
            aeb_active: false,
            state_code: 1,
            alive_cnt: 0,
            crc8: 0,
        });
        payload[11] ^= 0xFF;
        assert_eq!(decode_adas_cmd(&payload), Err(CanError::CrcFail));
        assert_eq!(decode_veh_state(&[0x01, 0x02]), Err(CanError::CrcFail));
        assert_eq!(decode_frame(0x999, &payload), Err(CanError::Dropped));
    }

    #[test]
    fn nominal_alive_rollover_passes() {
        let mut bus = VirtualCanBus::default();
        for i in 0..20u8 {
            let frame = CanFrame::AdasCmd(AdasCmdFrame {
                delta_rad: 0.01 * f32::from(i),
                accel_mps2: 0.5,
                aeb_active: false,
                state_code: 1,
                alive_cnt: i % 16,
                crc8: 0,
            });
            let rx = bus
                .step(&frame, f64::from(i) * 0.05)
                .expect("nominal frame passes");
            assert_eq!(rx.alive_cnt(), i % 16);
        }
        assert!(bus.state().healthy);
        assert_eq!(bus.state().alive_cnt, 3);
        assert_eq!(bus.state().dtc_mask, DTC_NONE);
        assert_eq!(bus.state().drop_count, 0);
        assert_eq!(bus.state().crc_err_count, 0);
        assert_eq!(bus.state().stale_count, 0);
    }

    #[test]
    fn fault_injection_drop_corrupt_freeze_and_recovery() {
        let cfg = CanFaultConfig {
            drop_every: 3,
            corrupt_crc_at: vec![1],
            freeze_at: vec![3],
            latency_s: 0.012,
            stale_timeout_s: 0.5,
            recover_after: 10,
        };
        let mut state = CanBusState::default();
        let mut statuses = Vec::new();
        for i in 0..5u8 {
            let frame = CanFrame::AdasCmd(AdasCmdFrame {
                delta_rad: 0.1,
                accel_mps2: -0.5,
                aeb_active: false,
                state_code: 2,
                alive_cnt: i % 16,
                crc8: 0,
            });
            let (next, res) = bus_step(&state, &frame, f64::from(i) * 0.05, &cfg);
            state = next;
            statuses.push(res.err().unwrap_or(CanError::Ok));
        }
        assert_eq!(
            statuses,
            [
                CanError::Ok,
                CanError::CrcFail,
                CanError::Dropped,
                CanError::AliveStall,
                CanError::Ok,
            ]
        );
        assert_eq!(state.crc_err_count, 1);
        assert_eq!(state.drop_count, 1);
        assert_eq!(state.alive_stall_count, 1);
        assert_ne!(state.dtc_mask & DTC_CRC_FAIL, 0);
        assert_ne!(state.dtc_mask & DTC_DROPPED, 0);
        assert_ne!(state.dtc_mask & DTC_ALIVE_STALL, 0);
        assert!(!state.healthy);
        assert!((state.latency_ms - 12.0).abs() < 1e-6);

        // 10 consecutive good frames recover health while keeping DTC latched
        let clean_cfg = CanFaultConfig {
            stale_timeout_s: 10.0,
            ..CanFaultConfig::default()
        };
        // Step 4 was already 1 good frame; 9 more reach recover_after == 10.
        for k in 1..=9u8 {
            let frame = CanFrame::AdasCmd(AdasCmdFrame {
                alive_cnt: (4 + k) % 16,
                ..AdasCmdFrame::default()
            });
            let (next, res) = bus_step(&state, &frame, 0.25 + f64::from(k) * 0.05, &clean_cfg);
            assert!(res.is_ok());
            state = next;
            assert_eq!(state.healthy, k == 9);
        }
        assert_ne!(state.dtc_mask & DTC_DROPPED, 0);

        // clear_dtc resets DTC mask
        let cleared = clear_dtc(&state);
        assert_eq!(cleared.dtc_mask, DTC_NONE);
        assert!(cleared.healthy);
    }

    #[test]
    fn stale_timeout_and_non_monotonic_guard() {
        let cfg = CanFaultConfig {
            stale_timeout_s: 0.15,
            ..CanFaultConfig::default()
        };
        let f = |cnt| {
            CanFrame::AdasCmd(AdasCmdFrame {
                alive_cnt: cnt,
                ..AdasCmdFrame::default()
            })
        };
        let (s1, r1) = bus_step(&CanBusState::default(), &f(0), 1.0, &cfg);
        assert!(r1.is_ok());

        // Timeout gap sets STALE and advances last_rx_t_s to avoid deadlock
        let (s2, r2) = bus_step(&s1, &f(1), 1.5, &cfg);
        assert_eq!(r2, Err(CanError::Stale));
        assert!((s2.last_rx_t_s - 1.5).abs() < 1e-12);

        // Subsequent in-window frame succeeds
        let (s3, r3) = bus_step(&s2, &f(2), 1.55, &cfg);
        assert!(r3.is_ok());

        // Non-monotonic timestamp rejected without regressing last_rx_t_s
        let (s4, r4) = bus_step(&s3, &f(3), 1.2, &cfg);
        assert_eq!(r4, Err(CanError::Stale));
        assert!((s4.last_rx_t_s - 1.55).abs() < 1e-12);
    }
}
