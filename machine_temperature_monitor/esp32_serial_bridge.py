#!/usr/bin/env python3
"""
ESP32 USB Serial Bridge Node for ROS 2 Humble.

Reads JSON Lines telemetry from the ESP32 DevKit V1 over USB serial,
validates incoming packets, publishes ROS 2 sensor and health topics with
appropriate DDS QoS profiles, triggers /machine/reset on hardware button press,
and forwards actuator commands back to the ESP32.

Transport layer is abstracted via BaseSerialTransport so it can be extended
to Wi-Fi sockets or micro-ROS without changing downstream ROS 2 nodes.
"""

import json
import math
import random
import time
from typing import Any, Dict, Optional, Tuple

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, Temperature
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import SetBool, Trigger

from machine_temperature_monitor.qos_profiles import (
    command_qos,
    reliable_state_qos,
    sensor_data_qos,
)

try:
    import serial
    from serial import SerialException
except ImportError:  # pragma: no cover - handled gracefully when pyserial absent
    serial = None

    class SerialException(Exception):
        """Fallback exception class when pyserial is not installed."""


GRAVITY_MPS2 = 9.80665
DEG_TO_RAD = math.pi / 180.0


def validate_telemetry_payload(raw_line: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Parse and validate one JSON Lines telemetry packet from ESP32.

    Returns (parsed_dict, error_reason). Returns (None, reason) if invalid or
    non-telemetry frame.
    """
    line = raw_line.strip()
    if not line:
        return None, 'empty_line'

    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        return None, f'json_decode_error: {exc.msg}'

    if not isinstance(data, dict):
        return None, 'payload_not_object'

    msg_type = data.get('type')
    if msg_type != 'telemetry':
        return None, f'non_telemetry_type:{msg_type}'

    required_bools = ('tc_ok', 'mpu_ok')
    for key in required_bools:
        if key not in data or not isinstance(data[key], bool):
            return None, f'missing_or_invalid_bool:{key}'

    numeric_keys = (
        'temp_c',
        'ax_g',
        'ay_g',
        'az_g',
        'vib_rms_g',
        'vib_peak_g',
    )
    for key in numeric_keys:
        val = data.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            return None, f'missing_or_invalid_number:{key}'
        if not math.isfinite(float(val)):
            return None, f'non_finite_number:{key}'

    temp_c = float(data['temp_c'])
    if data['tc_ok'] and not (-20.0 <= temp_c <= 1100.0):
        return None, f'temp_out_of_range:{temp_c}'

    vib_rms = float(data['vib_rms_g'])
    vib_peak = float(data['vib_peak_g'])
    if data['mpu_ok'] and (vib_rms < 0.0 or vib_peak < 0.0 or vib_rms > 32.0 or vib_peak > 32.0):
        return None, f'vib_out_of_range:{vib_rms},{vib_peak}'

    return data, ''


class BaseSerialTransport:
    """Abstract transport interface for serial / future Wi-Fi extensibility."""

    def open(self) -> bool:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def is_open(self) -> bool:
        raise NotImplementedError

    def readline(self) -> Optional[str]:
        raise NotImplementedError

    def writeline(self, line: str) -> bool:
        raise NotImplementedError


class PySerialTransport(BaseSerialTransport):
    """USB Serial transport backed by pyserial."""

    def __init__(self, port: str, baudrate: int, timeout_s: float = 0.05):
        self.port = port
        self.baudrate = baudrate
        self.timeout_s = timeout_s
        self._ser = None

    def open(self) -> bool:
        if serial is None:
            raise RuntimeError(
                'pyserial is not installed. Run: pip install pyserial'
            )
        self.close()
        self._ser = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            timeout=self.timeout_s,
            write_timeout=0.2,
        )
        # Clear boot noise
        self._ser.reset_input_buffer()
        return True

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None

    def is_open(self) -> bool:
        return self._ser is not None and bool(self._ser.is_open)

    def readline(self) -> Optional[str]:
        if not self.is_open():
            return None
        raw_bytes = self._ser.readline()
        if not raw_bytes:
            return None
        return raw_bytes.decode('utf-8', errors='replace')

    def writeline(self, line: str) -> bool:
        if not self.is_open():
            return False
        payload = (line.rstrip('\r\n') + '\n').encode('utf-8')
        self._ser.write(payload)
        return True


class SimulatedEsp32Transport(BaseSerialTransport):
    """
    Hardware-free Virtual ESP32 DevKit V1 + MAX6675 + MPU6050 serial emulator.

    Generates authentic 10 Hz JSON Lines hardware telemetry frames matching the
    ESP32 firmware protocol so the full hardware ROS 2 pipeline and dashboard
    can be showcased without physical hardware.
    """

    def __init__(self, rate_hz: float = 10.0, initial_temp_c: float = 68.0):
        self.period_s = 1.0 / max(1.0, rate_hz)
        self.initial_temp_c = float(initial_temp_c)
        self.temp_c = self.initial_temp_c
        self.ambient_c = 27.0
        self.coolant_active = True
        self.tc_connected = True
        self.mpu_connected = True
        self.high_vibration_fault = False
        self._open = False
        self._seq = 0
        self._start_ts = time.monotonic()
        self._last_emit = 0.0
        self._boot_emitted = False
        self.last_cmd: Dict[str, Any] = {}

    def open(self) -> bool:
        self._open = True
        self._start_ts = time.monotonic()
        self._last_emit = 0.0
        self._boot_emitted = False
        return True

    def close(self) -> None:
        self._open = False

    def is_open(self) -> bool:
        return self._open

    def reset(self) -> None:
        self.temp_c = self.initial_temp_c
        self.coolant_active = True
        self.tc_connected = True
        self.mpu_connected = True
        self.high_vibration_fault = False

    def readline(self) -> Optional[str]:
        if not self._open:
            return None

        if not self._boot_emitted:
            self._boot_emitted = True
            return json.dumps({
                'type': 'boot',
                'fw': 'esp32_virtual_showcase_v1.0',
                'baud': 115200,
            })

        now = time.monotonic()
        if self._last_emit > 0.0 and (now - self._last_emit) < self.period_s:
            return None
        self._last_emit = now
        self._seq += 1
        elapsed_s = now - self._start_ts

        # Thermal physics: spindle heat load vs coolant dissipation
        heat_load = 2.45
        coolant_eff = 0.062 if self.coolant_active else 0.014
        dt_step = self.period_s
        dT = ((heat_load - coolant_eff * (self.temp_c - self.ambient_c)) / 2.2) * dt_step
        self.temp_c = max(25.0, min(105.0, self.temp_c + dT + random.gauss(0.0, 0.05)))

        # MAX6675 quantization is 0.25 C
        tc_quantized = round(round(self.temp_c / 0.25) * 0.25, 2)

        # MPU6050 vibration features
        base_vib = 0.30 if self.high_vibration_fault else (
            0.036 + 0.008 * math.sin(0.25 * elapsed_s)
        )
        vib_rms = max(0.004, base_vib + random.gauss(0.0, 0.006))
        vib_peak = vib_rms * random.uniform(2.1, 3.0)
        gyro_rms = max(0.1, vib_rms * 25.0 + random.gauss(0.0, 0.12))

        payload = {
            'type': 'telemetry',
            'seq': self._seq,
            'ts_ms': int(elapsed_s * 1000.0),
            'temp_c': tc_quantized if self.tc_connected else 0.0,
            'tc_ok': bool(self.tc_connected),
            'tc_err': '' if self.tc_connected else 'thermocouple_open',
            'mpu_ok': bool(self.mpu_connected),
            'ax_g': round(random.gauss(0.0, vib_rms), 4) if self.mpu_connected else 0.0,
            'ay_g': round(random.gauss(0.0, vib_rms), 4) if self.mpu_connected else 0.0,
            'az_g': round(1.0 + random.gauss(0.0, vib_rms), 4) if self.mpu_connected else 0.0,
            'gx_dps': round(random.gauss(0.0, gyro_rms), 3) if self.mpu_connected else 0.0,
            'gy_dps': round(random.gauss(0.0, gyro_rms), 3) if self.mpu_connected else 0.0,
            'gz_dps': round(random.gauss(0.0, gyro_rms), 3) if self.mpu_connected else 0.0,
            'vib_rms_g': round(vib_rms, 4) if self.mpu_connected else 0.0,
            'vib_peak_g': round(vib_peak, 4) if self.mpu_connected else 0.0,
            'gyro_rms_dps': round(gyro_rms, 3) if self.mpu_connected else 0.0,
            'btn_reset': False,
            'comm_ok': True,
        }
        return json.dumps(payload)

    def writeline(self, line: str) -> bool:
        if not self._open:
            return False
        try:
            self.last_cmd = json.loads(line.strip())
        except json.JSONDecodeError:
            pass
        return True


class Esp32SerialBridge(Node):
    """ROS 2 bridge node connecting ESP32 USB serial telemetry to ROS 2 DDS."""

    def __init__(self, transport: Optional[BaseSerialTransport] = None, **kwargs):
        super().__init__('esp32_serial_bridge', **kwargs)

        self.declare_parameter('serial_port', '/dev/ttyUSB0')
        self.declare_parameter('baud_rate', 115200)
        self.declare_parameter('reconnect_interval_s', 2.0)
        self.declare_parameter('comm_timeout_s', 1.5)
        self.declare_parameter('frame_id', 'esp32_machine_frame')
        self.declare_parameter('simulate_hardware', False)
        self.declare_parameter('virtual_rate_hz', 10.0)
        self.declare_parameter('virtual_initial_temp_c', 68.0)

        self.serial_port = str(self.get_parameter('serial_port').value)
        self.baud_rate = int(self.get_parameter('baud_rate').value)
        self.reconnect_interval_s = float(self.get_parameter('reconnect_interval_s').value)
        self.comm_timeout_s = float(self.get_parameter('comm_timeout_s').value)
        self.frame_id = str(self.get_parameter('frame_id').value)
        self.simulate_hardware = bool(self.get_parameter('simulate_hardware').value) or (
            self.serial_port.strip().lower() in ('virtual', 'sim', 'simulated')
        )

        if transport is not None:
            self.transport = transport
        elif self.simulate_hardware:
            self.transport = SimulatedEsp32Transport(
                rate_hz=float(self.get_parameter('virtual_rate_hz').value),
                initial_temp_c=float(self.get_parameter('virtual_initial_temp_c').value),
            )
        else:
            self.transport = PySerialTransport(
                port=self.serial_port,
                baudrate=self.baud_rate,
                timeout_s=0.02,
            )

        # Publishers
        self.temp_pub = self.create_publisher(
            Temperature,
            '/machine/temperature',
            sensor_data_qos(depth=5, deadline_ms=250),
        )
        self.vib_pub = self.create_publisher(
            Imu,
            '/machine/vibration',
            sensor_data_qos(depth=10, deadline_ms=250),
        )
        self.vib_feat_pub = self.create_publisher(
            Float32MultiArray,
            '/machine/vibration_features',
            sensor_data_qos(depth=10, deadline_ms=250),
        )
        self.health_pub = self.create_publisher(
            DiagnosticArray,
            '/machine/sensor_health',
            reliable_state_qos(depth=10, transient_local=False),
        )

        # Command subscriber from actuator_controller
        self.cmd_sub = self.create_subscription(
            String,
            '/esp32/cmd_json',
            self.on_actuator_cmd,
            command_qos(depth=10),
        )

        # Client for hardware reset button -> /machine/reset
        self.reset_client = self.create_client(Trigger, '/machine/reset')

        # Communication & sensor state tracking
        self.last_connect_attempt = 0.0
        self.last_rx_monotonic: Optional[float] = None
        self.rx_valid_count = 0
        self.rx_invalid_count = 0
        self.last_tc_ok = False
        self.last_tc_err = 'not_connected'
        self.last_mpu_ok = False
        self.last_error = ''
        self.latest_cmd_json = json.dumps(
            {
                'type': 'cmd',
                'led_g': False,
                'led_y': True,
                'led_r': False,
                'buzzer': False,
                'ack_reset': False,
            }
        )
        self.last_btn_reset_call = 0.0

        # Timers: poll serial at 50 Hz, health + ping heartbeat at 1 Hz
        self.poll_timer = self.create_timer(0.02, self.poll_serial)
        self.health_timer = self.create_timer(1.0, self.publish_health_and_heartbeat)

        # Virtual hardware fault-injection services for hardware-free showcase
        if isinstance(self.transport, SimulatedEsp32Transport):
            self.create_service(SetBool, '/sensor/set_coolant', self._sim_set_coolant)
            self.create_service(SetBool, '/sensor/set_connected', self._sim_set_connected)
            self.create_service(SetBool, '/sensor/set_high_vibration', self._sim_set_vib)
            self.create_service(Trigger, '/sensor/reset_simulation', self._sim_reset)

        self._try_connect()
        self.get_logger().info(
            f'ESP32 Serial Bridge started (port={self.serial_port}, baud={self.baud_rate}, '
            f'virtual={isinstance(self.transport, SimulatedEsp32Transport)})'
        )

    def _sim_set_coolant(self, request, response):
        assert isinstance(self.transport, SimulatedEsp32Transport)
        self.transport.coolant_active = bool(request.data)
        state = 'ACTIVE' if self.transport.coolant_active else 'FAILED'
        response.success = True
        response.message = f'Virtual ESP32 coolant set to {state}'
        return response

    def _sim_set_connected(self, request, response):
        assert isinstance(self.transport, SimulatedEsp32Transport)
        self.transport.tc_connected = bool(request.data)
        state = 'CONNECTED' if self.transport.tc_connected else 'DISCONNECTED'
        response.success = True
        response.message = f'Virtual thermocouple set to {state}'
        return response

    def _sim_set_vib(self, request, response):
        assert isinstance(self.transport, SimulatedEsp32Transport)
        self.transport.high_vibration_fault = bool(request.data)
        state = 'HIGH_FAULT' if self.transport.high_vibration_fault else 'NORMAL'
        response.success = True
        response.message = f'Virtual MPU6050 vibration set to {state}'
        return response

    def _sim_reset(self, request, response):
        assert isinstance(self.transport, SimulatedEsp32Transport)
        self.transport.reset()
        response.success = True
        response.message = 'Virtual ESP32 hardware telemetry reset to nominal'
        return response

    def _try_connect(self) -> None:
        now = time.monotonic()
        if (now - self.last_connect_attempt) < self.reconnect_interval_s:
            return
        self.last_connect_attempt = now
        try:
            self.transport.open()
            self.last_error = ''
            self.get_logger().info(f'Connected to ESP32 on {self.serial_port}')
        except Exception as exc:
            self.last_error = str(exc)
            self.get_logger().warning(
                f'Waiting for ESP32 serial on {self.serial_port}: {exc}'
            )

    def poll_serial(self) -> None:
        if not self.transport.is_open():
            self._try_connect()
            return

        # Drain up to 10 queued lines per tick so node stays responsive
        for _ in range(10):
            try:
                line = self.transport.readline()
            except (SerialException, OSError) as exc:
                self.get_logger().error(f'Serial read error: {exc}. Reconnecting...')
                self.last_error = str(exc)
                self.transport.close()
                return

            if line is None:
                break
            self.process_line(line)

    def process_line(self, line: str) -> None:
        """Process one incoming JSON line from ESP32 (separated for unit testing)."""
        stripped = line.strip()
        if not stripped:
            return

        payload, err = validate_telemetry_payload(stripped)
        if payload is None:
            if err.startswith('non_telemetry_type:'):
                # Boot / warn / info frame from ESP32
                self.get_logger().info(f'ESP32 status frame: {stripped}')
                return
            self.rx_invalid_count += 1
            self.last_error = err
            self.get_logger().warning(f'Dropped malformed serial frame ({err}): {stripped}')
            return

        self.rx_valid_count += 1
        self.last_rx_monotonic = time.monotonic()
        self.last_error = ''

        now_ros = self.get_clock().now().to_msg()
        self.last_tc_ok = bool(payload['tc_ok'])
        self.last_tc_err = str(payload.get('tc_err', ''))
        self.last_mpu_ok = bool(payload['mpu_ok'])

        # 1. Publish Temperature ONLY when thermocouple is valid.
        #    When disconnected (tc_ok=False), withholding publishes lets
        #    temperature_monitor detect >1.0s timeout -> STALE automatically.
        if self.last_tc_ok:
            t_msg = Temperature()
            t_msg.header.stamp = now_ros
            t_msg.header.frame_id = self.frame_id
            t_msg.temperature = float(payload['temp_c'])
            t_msg.variance = 0.0625  # (0.25 C MAX6675 resolution)^2
            self.temp_pub.publish(t_msg)

        # 2. Publish IMU + Vibration features when MPU6050 is valid
        if self.last_mpu_ok:
            imu_msg = Imu()
            imu_msg.header.stamp = now_ros
            imu_msg.header.frame_id = self.frame_id
            imu_msg.linear_acceleration.x = float(payload['ax_g']) * GRAVITY_MPS2
            imu_msg.linear_acceleration.y = float(payload['ay_g']) * GRAVITY_MPS2
            imu_msg.linear_acceleration.z = float(payload['az_g']) * GRAVITY_MPS2
            imu_msg.angular_velocity.x = float(payload.get('gx_dps', 0.0)) * DEG_TO_RAD
            imu_msg.angular_velocity.y = float(payload.get('gy_dps', 0.0)) * DEG_TO_RAD
            imu_msg.angular_velocity.z = float(payload.get('gz_dps', 0.0)) * DEG_TO_RAD
            # Pack summary stats in orientation_covariance[0..2]? Keep standard -1 unknown orientation
            imu_msg.orientation_covariance[0] = -1.0
            self.vib_pub.publish(imu_msg)

            feat_msg = Float32MultiArray()
            feat_msg.data = [
                float(payload['vib_rms_g']),
                float(payload['vib_peak_g']),
                float(payload.get('gyro_rms_dps', 0.0)),
            ]
            self.vib_feat_pub.publish(feat_msg)

        # 3. Hardware reset push button handling
        if bool(payload.get('btn_reset', False)):
            self._trigger_hardware_reset()

    def _trigger_hardware_reset(self) -> None:
        now = time.monotonic()
        if (now - self.last_btn_reset_call) < 0.5:
            return
        self.last_btn_reset_call = now

        if not self.reset_client.service_is_ready():
            self.get_logger().warning('Hardware reset button pressed, but /machine/reset unavailable')
            return

        self.get_logger().info('Hardware reset button pressed -> calling /machine/reset')
        future = self.reset_client.call_async(Trigger.Request())
        future.add_done_callback(self._on_reset_response)

    def _on_reset_response(self, future) -> None:
        try:
            res = future.result()
            self.get_logger().info(
                f'Hardware reset result: success={res.success} | {res.message}'
            )
            ack = json.dumps({'type': 'cmd', 'ack_reset': True})
            self._send_serial_line(ack)
        except Exception as exc:
            self.get_logger().error(f'Reset service call failed: {exc}')

    def on_actuator_cmd(self, msg: String) -> None:
        self.latest_cmd_json = msg.data
        self._send_serial_line(msg.data)

    def _send_serial_line(self, line: str) -> None:
        if not self.transport.is_open():
            return
        try:
            self.transport.writeline(line)
        except (SerialException, OSError) as exc:
            self.get_logger().error(f'Serial write error: {exc}')
            self.last_error = str(exc)
            self.transport.close()

    def publish_health_and_heartbeat(self) -> None:
        # Send heartbeat / latest actuator state to ESP32 every 1 s
        self._send_serial_line(self.latest_cmd_json)

        now = time.monotonic()
        rx_age = (
            (now - self.last_rx_monotonic)
            if self.last_rx_monotonic is not None
            else float('inf')
        )
        comm_alive = self.transport.is_open() and (rx_age <= self.comm_timeout_s)

        diag_arr = DiagnosticArray()
        diag_arr.header.stamp = self.get_clock().now().to_msg()

        status = DiagnosticStatus()
        status.name = 'ESP32 Hardware & Serial Link Health'
        status.hardware_id = self.serial_port

        if not self.transport.is_open():
            status.level = DiagnosticStatus.ERROR
            status.message = f'Serial disconnected ({self.last_error or self.serial_port})'
        elif not comm_alive:
            status.level = DiagnosticStatus.ERROR
            status.message = f'Serial telemetry timeout ({rx_age:.2f} s > {self.comm_timeout_s:.1f} s)'
        elif not self.last_tc_ok:
            status.level = DiagnosticStatus.ERROR
            status.message = f'MAX6675 thermocouple fault: {self.last_tc_err}'
        elif not self.last_mpu_ok:
            status.level = DiagnosticStatus.WARN
            status.message = 'MPU6050 IMU offline or I2C read error'
        else:
            status.level = DiagnosticStatus.OK
            status.message = 'ESP32 serial, MAX6675, and MPU6050 healthy'

        status.values = [
            KeyValue(key='serial_open', value=str(self.transport.is_open())),
            KeyValue(key='comm_alive', value=str(comm_alive)),
            KeyValue(key='tc_ok', value=str(self.last_tc_ok)),
            KeyValue(key='tc_err', value=self.last_tc_err),
            KeyValue(key='mpu_ok', value=str(self.last_mpu_ok)),
            KeyValue(key='rx_valid_count', value=str(self.rx_valid_count)),
            KeyValue(key='rx_invalid_count', value=str(self.rx_invalid_count)),
            KeyValue(
                key='last_rx_age_s',
                value=f'{rx_age:.2f}' if math.isfinite(rx_age) else 'inf',
            ),
        ]

        diag_arr.status.append(status)
        self.health_pub.publish(diag_arr)

    def destroy_node(self) -> bool:
        self.transport.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = Esp32SerialBridge()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
