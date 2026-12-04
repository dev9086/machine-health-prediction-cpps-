"""Unit tests for Stage 4 & 5: ESP32 serial validation, bridge, and actuator logic."""

import json
import pytest
import rclpy

from rclpy.parameter import Parameter

from machine_temperature_monitor.actuator_controller import compute_actuator_state
from machine_temperature_monitor.esp32_serial_bridge import (
    BaseSerialTransport,
    Esp32SerialBridge,
    SimulatedEsp32Transport,
    validate_telemetry_payload,
)


class MockSerialTransport(BaseSerialTransport):
    """In-memory serial transport for hardware-free unit testing."""

    def __init__(self, lines=None):
        self._lines = list(lines or [])
        self._open = False
        self.written = []

    def open(self) -> bool:
        self._open = True
        return True

    def close(self) -> None:
        self._open = False

    def is_open(self) -> bool:
        return self._open

    def readline(self):
        if not self._lines:
            return None
        return self._lines.pop(0)

    def writeline(self, line: str) -> bool:
        self.written.append(line)
        return True


def test_validate_telemetry_payload_cases():
    valid = json.dumps({
        'type': 'telemetry',
        'seq': 1,
        'ts_ms': 1000,
        'temp_c': 76.25,
        'tc_ok': True,
        'tc_err': '',
        'mpu_ok': True,
        'ax_g': 0.01,
        'ay_g': -0.02,
        'az_g': 1.00,
        'vib_rms_g': 0.02,
        'vib_peak_g': 0.05,
        'gyro_rms_dps': 0.8,
        'btn_reset': False,
    })
    parsed, err = validate_telemetry_payload(valid)
    assert parsed is not None
    assert err == ''
    assert parsed['temp_c'] == 76.25

    # Malformed JSON
    parsed_bad, err_bad = validate_telemetry_payload('{bad json')
    assert parsed_bad is None
    assert err_bad.startswith('json_decode_error')

    # Non-telemetry boot packet
    parsed_boot, err_boot = validate_telemetry_payload('{"type":"boot"}')
    assert parsed_boot is None
    assert err_boot == 'non_telemetry_type:boot'

    # Out of range temperature when tc_ok=True
    oob = json.dumps({
        'type': 'telemetry', 'tc_ok': True, 'mpu_ok': True,
        'temp_c': 1500.0, 'ax_g': 0.0, 'ay_g': 0.0, 'az_g': 1.0,
        'vib_rms_g': 0.01, 'vib_peak_g': 0.02,
    })
    parsed_oob, err_oob = validate_telemetry_payload(oob)
    assert parsed_oob is None
    assert err_oob.startswith('temp_out_of_range')

    # Thermocouple disconnected (tc_ok=False) should still be accepted as a fault frame
    tc_disc = json.dumps({
        'type': 'telemetry', 'tc_ok': False, 'tc_err': 'thermocouple_open',
        'mpu_ok': True, 'temp_c': 0.0, 'ax_g': 0.0, 'ay_g': 0.0, 'az_g': 1.0,
        'vib_rms_g': 0.01, 'vib_peak_g': 0.02,
    })
    parsed_tc, err_tc = validate_telemetry_payload(tc_disc)
    assert parsed_tc is not None
    assert parsed_tc['tc_ok'] is False


def test_esp32_serial_bridge_with_mock_transport(rclpy_init):
    transport = MockSerialTransport()
    node = Esp32SerialBridge(transport=transport)

    assert node.transport.is_open() is True

    good_line = json.dumps({
        'type': 'telemetry', 'tc_ok': True, 'tc_err': '', 'mpu_ok': True,
        'temp_c': 74.5, 'ax_g': 0.01, 'ay_g': 0.01, 'az_g': 0.99,
        'gx_dps': 0.1, 'gy_dps': 0.2, 'gz_dps': 0.0,
        'vib_rms_g': 0.03, 'vib_peak_g': 0.07, 'gyro_rms_dps': 0.5,
        'btn_reset': False,
    })
    node.process_line(good_line)
    assert node.rx_valid_count == 1
    assert node.last_tc_ok is True
    assert node.last_mpu_ok is True

    # Simulate thermocouple disconnect frame
    tc_fault_line = json.dumps({
        'type': 'telemetry', 'tc_ok': False, 'tc_err': 'thermocouple_open',
        'mpu_ok': True, 'temp_c': 0.0, 'ax_g': 0.0, 'ay_g': 0.0, 'az_g': 1.0,
        'vib_rms_g': 0.01, 'vib_peak_g': 0.02, 'btn_reset': False,
    })
    node.process_line(tc_fault_line)
    assert node.rx_valid_count == 2
    assert node.last_tc_ok is False
    assert node.last_tc_err == 'thermocouple_open'

    # Simulate malformed frame
    node.process_line('corrupted_serial_noise')
    assert node.rx_invalid_count == 1

    node.destroy_node()


def test_actuator_state_truth_table():
    normal = compute_actuator_state('NORMAL', False, 'NORMAL', False)
    assert normal['led_g'] is True and normal['led_y'] is False and normal['led_r'] is False
    assert normal['buzzer'] is False and normal['fan'] is False

    warning = compute_actuator_state('NORMAL', False, 'WARNING', False)
    assert warning['led_y'] is True and warning['led_g'] is False and warning['fan'] is True
    assert warning['buzzer'] is False

    anomalous = compute_actuator_state('NORMAL', False, 'ANOMALOUS', False)
    assert anomalous['led_y'] is True and anomalous['buzzer'] is False and anomalous['fan'] is True

    alarm = compute_actuator_state('ALARM', True, 'CRITICAL', False)
    assert alarm['led_r'] is True and alarm['buzzer'] is True and alarm['fan'] is True

    stale = compute_actuator_state('STALE', False, 'NORMAL', False, buzz_on_stale=False)
    assert stale['led_r'] is True and stale['led_y'] is True and stale['buzzer'] is False


def test_virtual_esp32_hardware_transport(rclpy_init):
    node = Esp32SerialBridge(
        parameter_overrides=[Parameter('serial_port', Parameter.Type.STRING, 'virtual')]
    )
    assert isinstance(node.transport, SimulatedEsp32Transport)
    assert node.transport.is_open() is True

    # Poll virtual hardware frames: boot packet + telemetry packet
    node.poll_serial()
    assert node.rx_valid_count >= 1
    assert node.last_tc_ok is True
    assert node.last_mpu_ok is True
    node.destroy_node()
