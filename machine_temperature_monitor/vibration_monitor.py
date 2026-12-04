#!/usr/bin/env python3
"""
Vibration Monitor Node for Machine Health Monitoring.

Subscribes to /machine/vibration (sensor_msgs/Imu) and
/machine/vibration_features (std_msgs/Float32MultiArray), computes rolling
window vibration statistics (RMS, peak, mean, std, crest factor, gyro RMS),
detects stale IMU telemetry, and classifies vibration severity.
"""

from collections import deque
import json
import math
import time
from typing import Deque, Dict, Optional

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, Float32MultiArray, String

from machine_temperature_monitor.qos_profiles import (
    reliable_state_qos,
    sensor_data_qos,
)


def classify_vibration(
    rms_g: float,
    peak_g: float,
    warning_rms_g: float = 0.15,
    critical_rms_g: float = 0.35,
    peak_limit_g: float = 0.75,
) -> str:
    """Classify machine vibration severity using RMS and peak limits."""
    if rms_g >= critical_rms_g or peak_g >= peak_limit_g:
        return 'CRITICAL'
    if rms_g >= warning_rms_g:
        return 'WARNING'
    return 'NORMAL'


class VibrationMonitor(Node):
    """Processes IMU vibration telemetry and detects abnormal mechanical vibration."""

    def __init__(self):
        super().__init__('vibration_monitor')

        self.declare_parameter('window_size', 20)  # 2.0 s at 10 Hz
        self.declare_parameter('warning_rms_g', 0.15)
        self.declare_parameter('critical_rms_g', 0.35)
        self.declare_parameter('peak_limit_g', 0.75)
        self.declare_parameter('stale_timeout', 1.5)

        self.window_size = max(1, int(self.get_parameter('window_size').value))
        self.warning_rms_g = float(self.get_parameter('warning_rms_g').value)
        self.critical_rms_g = float(self.get_parameter('critical_rms_g').value)
        self.peak_limit_g = float(self.get_parameter('peak_limit_g').value)
        self.stale_timeout = float(self.get_parameter('stale_timeout').value)

        self.rms_history: Deque[float] = deque(maxlen=self.window_size)
        self.peak_history: Deque[float] = deque(maxlen=self.window_size)
        self.gyro_history: Deque[float] = deque(maxlen=self.window_size)

        self.last_rx_monotonic: Optional[float] = None
        self.latest_imu_ax = 0.0
        self.latest_imu_ay = 0.0
        self.latest_imu_az = 0.0
        self.vib_status = 'STALE'

        # Subscriptions (deadline_ms=0 on subscribers for universal publisher compatibility)
        self.create_subscription(
            Imu,
            '/machine/vibration',
            self.on_imu,
            sensor_data_qos(depth=10, deadline_ms=0),
        )
        self.create_subscription(
            Float32MultiArray,
            '/machine/vibration_features',
            self.on_features,
            sensor_data_qos(depth=10, deadline_ms=0),
        )

        # Publishers
        self.alert_pub = self.create_publisher(
            Bool,
            '/machine/vibration_alert',
            reliable_state_qos(depth=10, transient_local=True),
        )
        self.summary_pub = self.create_publisher(
            String,
            '/machine/vibration_summary',
            reliable_state_qos(depth=10, transient_local=True),
        )

        self.watchdog_timer = self.create_timer(0.2, self.check_stale)
        self.get_logger().info(
            f'Vibration Monitor started (warn={self.warning_rms_g}g, '
            f'crit={self.critical_rms_g}g, peak={self.peak_limit_g}g)'
        )

    def on_imu(self, msg: Imu) -> None:
        self.latest_imu_ax = float(msg.linear_acceleration.x)
        self.latest_imu_ay = float(msg.linear_acceleration.y)
        self.latest_imu_az = float(msg.linear_acceleration.z)

    def on_features(self, msg: Float32MultiArray) -> None:
        if len(msg.data) < 2:
            return

        rms_g = float(msg.data[0])
        peak_g = float(msg.data[1])
        gyro_dps = float(msg.data[2]) if len(msg.data) > 2 else 0.0

        if not (math.isfinite(rms_g) and math.isfinite(peak_g) and math.isfinite(gyro_dps)):
            return

        self.last_rx_monotonic = time.monotonic()
        self.rms_history.append(rms_g)
        self.peak_history.append(peak_g)
        self.gyro_history.append(gyro_dps)

        self._evaluate_and_publish(rms_g, peak_g, gyro_dps)

    def compute_window_stats(self) -> Dict[str, float]:
        n = len(self.rms_history)
        if n == 0:
            return {
                'rolling_mean_g': 0.0,
                'rolling_std_g': 0.0,
                'rolling_peak_g': 0.0,
                'crest_factor': 0.0,
                'gyro_rms_dps': 0.0,
            }
        mean_rms = sum(self.rms_history) / n
        var = sum((x - mean_rms) ** 2 for x in self.rms_history) / n
        std_rms = math.sqrt(var)
        max_peak = max(self.peak_history) if self.peak_history else 0.0
        mean_gyro = sum(self.gyro_history) / len(self.gyro_history)
        crest = (max_peak / mean_rms) if mean_rms > 1e-6 else 0.0
        return {
            'rolling_mean_g': mean_rms,
            'rolling_std_g': std_rms,
            'rolling_peak_g': max_peak,
            'crest_factor': crest,
            'gyro_rms_dps': mean_gyro,
        }

    def _evaluate_and_publish(self, rms_g: float, peak_g: float, gyro_dps: float) -> None:
        stats = self.compute_window_stats()
        self.vib_status = classify_vibration(
            rms_g=rms_g,
            peak_g=max(peak_g, stats['rolling_peak_g']),
            warning_rms_g=self.warning_rms_g,
            critical_rms_g=self.critical_rms_g,
            peak_limit_g=self.peak_limit_g,
        )

        alert = self.vib_status in ('WARNING', 'CRITICAL')
        alert_msg = Bool()
        alert_msg.data = alert
        self.alert_pub.publish(alert_msg)

        summary = {
            'timestamp': time.time(),
            'vib_status': self.vib_status,
            'vib_rms_g': round(rms_g, 5),
            'vib_peak_g': round(peak_g, 5),
            'rolling_mean_g': round(stats['rolling_mean_g'], 5),
            'rolling_std_g': round(stats['rolling_std_g'], 5),
            'rolling_peak_g': round(stats['rolling_peak_g'], 5),
            'crest_factor': round(stats['crest_factor'], 3),
            'gyro_rms_dps': round(gyro_dps, 3),
        }
        sum_msg = String()
        sum_msg.data = json.dumps(summary)
        self.summary_pub.publish(sum_msg)

    def check_stale(self) -> None:
        if self.last_rx_monotonic is None:
            if self.vib_status != 'STALE':
                self.vib_status = 'STALE'
                self._publish_stale()
            return

        elapsed = time.monotonic() - self.last_rx_monotonic
        if elapsed > self.stale_timeout and self.vib_status != 'STALE':
            self.get_logger().warning(
                f'Vibration sensor stale ({elapsed:.2f}s > {self.stale_timeout:.1f}s)'
            )
            self.vib_status = 'STALE'
            self._publish_stale()

    def _publish_stale(self) -> None:
        alert_msg = Bool()
        alert_msg.data = False
        self.alert_pub.publish(alert_msg)

        sum_msg = String()
        sum_msg.data = json.dumps({
            'timestamp': time.time(),
            'vib_status': 'STALE',
            'vib_rms_g': 0.0,
            'vib_peak_g': 0.0,
            'rolling_mean_g': 0.0,
            'rolling_std_g': 0.0,
            'rolling_peak_g': 0.0,
            'crest_factor': 0.0,
            'gyro_rms_dps': 0.0,
        })
        self.summary_pub.publish(sum_msg)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = VibrationMonitor()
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
