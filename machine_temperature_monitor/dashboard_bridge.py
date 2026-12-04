#!/usr/bin/env python3
"""
Dashboard Bridge Node (ROS 2 <-> SQLite WAL <-> Streamlit).

Subscribes to all processed ROS 2 machine topics, maintains a concurrent-safe
SQLite WAL database for real-time telemetry, alarm/event logs, communication
health, and processes reset/simulation commands queued by the Streamlit UI.
"""

from datetime import datetime, timezone
import json
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional

from diagnostic_msgs.msg import DiagnosticArray
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Temperature
from std_msgs.msg import Bool, Float32MultiArray, String
from std_srvs.srv import SetBool, Trigger

from machine_temperature_monitor.qos_profiles import (
    reliable_state_qos,
    sensor_data_qos,
)


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS live_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    updated_at REAL,
    updated_iso TEXT,
    raw_temp_c REAL,
    filtered_temp_c REAL,
    machine_status TEXT,
    alarm_active INTEGER,
    fan_status INTEGER,
    vib_rms_g REAL,
    vib_peak_g REAL,
    gyro_rms_dps REAL,
    crest_factor REAL,
    vib_status TEXT,
    is_anomaly INTEGER,
    anomaly_score REAL,
    health_class TEXT,
    pred_1min_c REAL,
    pred_3min_c REAL,
    pred_5min_c REAL,
    model_ready INTEGER,
    model_source TEXT,
    model_disclaimer TEXT,
    ml_extra_json TEXT,
    last_temp_rx_ts REAL,
    last_vib_rx_ts REAL
);

CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    ts_iso TEXT NOT NULL,
    raw_temp_c REAL,
    filtered_temp_c REAL,
    pred_1min_c REAL,
    vib_rms_g REAL,
    vib_peak_g REAL,
    anomaly_score REAL,
    is_anomaly INTEGER,
    machine_status TEXT,
    health_class TEXT,
    alarm_active INTEGER
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    ts_iso TEXT NOT NULL,
    severity TEXT NOT NULL,
    category TEXT NOT NULL,
    message TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS comms_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    updated_at REAL,
    serial_open INTEGER,
    comm_alive INTEGER,
    tc_ok INTEGER,
    tc_err TEXT,
    mpu_ok INTEGER,
    rx_valid_count INTEGER,
    rx_invalid_count INTEGER,
    last_rx_age_s REAL,
    esp32_diag_msg TEXT,
    ros_nodes_json TEXT
);

CREATE TABLE IF NOT EXISTS ui_commands (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    command TEXT NOT NULL,
    arg TEXT,
    status TEXT NOT NULL DEFAULT 'PENDING',
    result_msg TEXT
);
"""


class DashboardBridge(Node):
    """Bridges live ROS 2 DDS topics and services to the Streamlit dashboard."""

    def __init__(self, db_path: Optional[str] = None):
        super().__init__('dashboard_bridge')

        default_db = os.path.join(os.getcwd(), 'data', 'machine_telemetry.db')
        self.declare_parameter('db_path', default_db)
        self.declare_parameter('record_rate_hz', 2.0)
        self.declare_parameter('max_history_rows', 20000)

        self.db_path = db_path or str(self.get_parameter('db_path').value)
        self.record_rate_hz = float(self.get_parameter('record_rate_hz').value)
        self.max_history_rows = int(self.get_parameter('max_history_rows').value)

        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, timeout=3.0, check_same_thread=False)
        if os.path.abspath(self.db_path).startswith('/mnt/'):
            self.conn.executescript(
                SCHEMA_SQL.replace('PRAGMA journal_mode=WAL;', 'PRAGMA journal_mode=TRUNCATE;\nPRAGMA busy_timeout=3000;')
            )
        else:
            self.conn.executescript(SCHEMA_SQL)
        cols = {
            row[1] for row in self.conn.execute('PRAGMA table_info(live_state)').fetchall()
        }
        if 'ml_extra_json' not in cols:
            self.conn.execute('ALTER TABLE live_state ADD COLUMN ml_extra_json TEXT')
        self.conn.commit()

        # Internal state cache
        self.state: Dict[str, Any] = {
            'raw_temp_c': None,
            'filtered_temp_c': None,
            'machine_status': 'STALE',
            'alarm_active': False,
            'fan_status': False,
            'vib_rms_g': 0.0,
            'vib_peak_g': 0.0,
            'gyro_rms_dps': 0.0,
            'crest_factor': 0.0,
            'vib_status': 'STALE',
            'is_anomaly': False,
            'anomaly_score': 0.0,
            'health_class': 'CRITICAL',
            'pred_1min_c': None,
            'pred_3min_c': None,
            'pred_5min_c': None,
            'model_ready': False,
            'model_source': 'UNKNOWN',
            'model_disclaimer': 'Awaiting ML node...',
            'ml_extra_json': '{}',
            'last_temp_rx_ts': None,
            'last_vib_rx_ts': None,
        }
        self.comms: Dict[str, Any] = {
            'serial_open': False,
            'comm_alive': False,
            'tc_ok': False,
            'tc_err': 'awaiting_telemetry',
            'mpu_ok': False,
            'rx_valid_count': 0,
            'rx_invalid_count': 0,
            'last_rx_age_s': None,
            'esp32_diag_msg': 'Awaiting sensor health...',
            'ros_nodes': [],
        }

        # Previous states for edge-triggered event logging
        self._prev_status: Optional[str] = None
        self._prev_health: Optional[str] = None
        self._prev_tc_ok: Optional[bool] = None
        self._prev_comm_alive: Optional[bool] = None
        self._sample_counter = 0

        # Subscriptions
        self.create_subscription(
            Temperature, '/machine/temperature', self.on_raw_temp,
            sensor_data_qos(depth=5, deadline_ms=0),
        )
        self.create_subscription(
            Temperature, '/machine/filtered_temperature', self.on_filt_temp,
            sensor_data_qos(depth=5, deadline_ms=0),
        )
        self.create_subscription(
            String, '/machine/status', self.on_status,
            reliable_state_qos(depth=10, transient_local=True),
        )
        self.create_subscription(
            Bool, '/machine/alarm', self.on_alarm,
            reliable_state_qos(depth=10, transient_local=True),
        )
        self.create_subscription(
            Bool, '/machine/fan_status', self.on_fan,
            reliable_state_qos(depth=10, transient_local=True),
        )
        self.create_subscription(
            String, '/machine/vibration_summary', self.on_vib_summary,
            reliable_state_qos(depth=10, transient_local=True),
        )
        self.create_subscription(
            String, '/machine/anomaly', self.on_anomaly,
            reliable_state_qos(depth=10, transient_local=True),
        )
        self.create_subscription(
            Float32MultiArray, '/machine/predicted_temperature', self.on_pred_array,
            reliable_state_qos(depth=10, transient_local=False),
        )
        self.create_subscription(
            DiagnosticArray, '/machine/sensor_health', self.on_sensor_health,
            reliable_state_qos(depth=10, transient_local=False),
        )

        # Service clients for UI actions
        self.reset_cli = self.create_client(Trigger, '/machine/reset')
        self.coolant_cli = self.create_client(SetBool, '/sensor/set_coolant')
        self.conn_cli = self.create_client(SetBool, '/sensor/set_connected')
        self.vib_fault_cli = self.create_client(SetBool, '/sensor/set_high_vibration')
        self.sim_reset_cli = self.create_client(Trigger, '/sensor/reset_simulation')

        period = 1.0 / max(0.5, self.record_rate_hz)
        self.persist_timer = self.create_timer(period, self.persist_tick)
        self.cmd_timer = self.create_timer(0.25, self.poll_ui_commands)

        self.log_event('INFO', 'SYSTEM', 'Dashboard bridge initialized')
        self.get_logger().info(f'Dashboard Bridge started (db={self.db_path})')

    # ---------------- Topic Callbacks ----------------
    def on_raw_temp(self, msg: Temperature) -> None:
        self.state['raw_temp_c'] = float(msg.temperature)
        self.state['last_temp_rx_ts'] = time.time()

    def on_filt_temp(self, msg: Temperature) -> None:
        self.state['filtered_temp_c'] = float(msg.temperature)

    def on_status(self, msg: String) -> None:
        new_status = str(msg.data)
        self.state['machine_status'] = new_status
        if new_status != self._prev_status:
            sev = 'CRITICAL' if new_status in ('ALARM', 'STALE') else 'INFO'
            self.log_event(sev, 'STATUS', f'Machine status changed to {new_status}')
            self._prev_status = new_status

    def on_alarm(self, msg: Bool) -> None:
        self.state['alarm_active'] = bool(msg.data)

    def on_fan(self, msg: Bool) -> None:
        self.state['fan_status'] = bool(msg.data)

    def on_vib_summary(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        self.state['vib_rms_g'] = float(data.get('vib_rms_g', 0.0))
        self.state['vib_peak_g'] = float(data.get('vib_peak_g', 0.0))
        self.state['gyro_rms_dps'] = float(data.get('gyro_rms_dps', 0.0))
        self.state['crest_factor'] = float(data.get('crest_factor', 0.0))
        self.state['vib_status'] = str(data.get('vib_status', 'STALE'))
        if self.state['vib_status'] != 'STALE':
            self.state['last_vib_rx_ts'] = time.time()

    def on_anomaly(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        self.state['is_anomaly'] = bool(data.get('is_anomaly', False))
        self.state['anomaly_score'] = float(data.get('anomaly_score', 0.0))
        new_health = str(data.get('health_class', 'NORMAL'))
        self.state['health_class'] = new_health
        self.state['pred_1min_c'] = data.get('pred_1min_c')
        self.state['pred_3min_c'] = data.get('pred_3min_c')
        self.state['pred_5min_c'] = data.get('pred_5min_c')
        self.state['model_ready'] = bool(data.get('model_ready', False))
        self.state['model_source'] = str(data.get('model_source', 'UNKNOWN'))
        self.state['model_disclaimer'] = str(data.get('disclaimer', ''))
        self.state['ml_extra_json'] = msg.data

        if new_health != self._prev_health:
            if new_health in ('WARNING', 'CRITICAL', 'ANOMALOUS'):
                sev = 'CRITICAL' if new_health == 'CRITICAL' else 'WARNING'
                self.log_event(sev, 'ML_HEALTH', f'Health classification: {new_health}')
            elif self._prev_health in ('WARNING', 'CRITICAL', 'ANOMALOUS'):
                self.log_event('INFO', 'ML_HEALTH', 'Health classification returned to NORMAL')
            self._prev_health = new_health

    def on_pred_array(self, msg: Float32MultiArray) -> None:
        if len(msg.data) >= 3:
            self.state['pred_1min_c'] = float(msg.data[0])
            self.state['pred_3min_c'] = float(msg.data[1])
            self.state['pred_5min_c'] = float(msg.data[2])

    def on_sensor_health(self, msg: DiagnosticArray) -> None:
        if not msg.status:
            return
        st = msg.status[0]
        kv = {item.key: item.value for item in st.values}
        serial_open = kv.get('serial_open', 'False') == 'True'
        comm_alive = kv.get('comm_alive', 'False') == 'True'
        tc_ok = kv.get('tc_ok', 'False') == 'True'
        tc_err = kv.get('tc_err', '')
        mpu_ok = kv.get('mpu_ok', 'False') == 'True'

        try:
            rx_age = float(kv['last_rx_age_s']) if kv.get('last_rx_age_s') not in (None, 'inf') else None
        except ValueError:
            rx_age = None

        self.comms.update({
            'serial_open': serial_open,
            'comm_alive': comm_alive,
            'tc_ok': tc_ok,
            'tc_err': tc_err,
            'mpu_ok': mpu_ok,
            'rx_valid_count': int(kv.get('rx_valid_count', 0)),
            'rx_invalid_count': int(kv.get('rx_invalid_count', 0)),
            'last_rx_age_s': rx_age,
            'esp32_diag_msg': st.message,
        })

        if self._prev_tc_ok is True and not tc_ok:
            self.log_event('CRITICAL', 'SENSOR', f'Thermocouple disconnected: {tc_err}')
        elif self._prev_tc_ok is False and tc_ok:
            self.log_event('INFO', 'SENSOR', 'Thermocouple connection restored')
        self._prev_tc_ok = tc_ok

        if self._prev_comm_alive is True and not comm_alive:
            self.log_event('CRITICAL', 'COMMS', 'ESP32 serial communication lost')
        elif self._prev_comm_alive is False and comm_alive:
            self.log_event('INFO', 'COMMS', 'ESP32 serial communication restored')
        self._prev_comm_alive = comm_alive

    # ---------------- SQLite Persistence ----------------
    def log_event(self, severity: str, category: str, message: str) -> None:
        now = time.time()
        iso = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            'INSERT INTO events (ts, ts_iso, severity, category, message) VALUES (?, ?, ?, ?, ?)',
            (now, iso, severity, category, message),
        )
        self.conn.commit()

    def persist_tick(self) -> None:
        now = time.time()
        iso = datetime.now(timezone.utc).isoformat()

        # Refresh discovered ROS 2 node names every tick
        try:
            self.comms['ros_nodes'] = sorted(self.get_node_names())
        except Exception:
            pass

        self.conn.execute(
            """
            INSERT INTO live_state (
                id, updated_at, updated_iso, raw_temp_c, filtered_temp_c,
                machine_status, alarm_active, fan_status,
                vib_rms_g, vib_peak_g, gyro_rms_dps, crest_factor, vib_status,
                is_anomaly, anomaly_score, health_class,
                pred_1min_c, pred_3min_c, pred_5min_c, model_ready,
                model_source, model_disclaimer, ml_extra_json, last_temp_rx_ts, last_vib_rx_ts
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                updated_at=excluded.updated_at,
                updated_iso=excluded.updated_iso,
                raw_temp_c=excluded.raw_temp_c,
                filtered_temp_c=excluded.filtered_temp_c,
                machine_status=excluded.machine_status,
                alarm_active=excluded.alarm_active,
                fan_status=excluded.fan_status,
                vib_rms_g=excluded.vib_rms_g,
                vib_peak_g=excluded.vib_peak_g,
                gyro_rms_dps=excluded.gyro_rms_dps,
                crest_factor=excluded.crest_factor,
                vib_status=excluded.vib_status,
                is_anomaly=excluded.is_anomaly,
                anomaly_score=excluded.anomaly_score,
                health_class=excluded.health_class,
                pred_1min_c=excluded.pred_1min_c,
                pred_3min_c=excluded.pred_3min_c,
                pred_5min_c=excluded.pred_5min_c,
                model_ready=excluded.model_ready,
                model_source=excluded.model_source,
                model_disclaimer=excluded.model_disclaimer,
                ml_extra_json=excluded.ml_extra_json,
                last_temp_rx_ts=excluded.last_temp_rx_ts,
                last_vib_rx_ts=excluded.last_vib_rx_ts
            """,
            (
                now,
                iso,
                self.state['raw_temp_c'],
                self.state['filtered_temp_c'],
                self.state['machine_status'],
                int(self.state['alarm_active']),
                int(self.state['fan_status']),
                self.state['vib_rms_g'],
                self.state['vib_peak_g'],
                self.state['gyro_rms_dps'],
                self.state['crest_factor'],
                self.state['vib_status'],
                int(self.state['is_anomaly']),
                self.state['anomaly_score'],
                self.state['health_class'],
                self.state['pred_1min_c'],
                self.state['pred_3min_c'],
                self.state['pred_5min_c'],
                int(self.state['model_ready']),
                self.state['model_source'],
                self.state['model_disclaimer'],
                self.state['ml_extra_json'],
                self.state['last_temp_rx_ts'],
                self.state['last_vib_rx_ts'],
            ),
        )

        self.conn.execute(
            """
            INSERT INTO comms_state (
                id, updated_at, serial_open, comm_alive, tc_ok, tc_err, mpu_ok,
                rx_valid_count, rx_invalid_count, last_rx_age_s, esp32_diag_msg, ros_nodes_json
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                updated_at=excluded.updated_at,
                serial_open=excluded.serial_open,
                comm_alive=excluded.comm_alive,
                tc_ok=excluded.tc_ok,
                tc_err=excluded.tc_err,
                mpu_ok=excluded.mpu_ok,
                rx_valid_count=excluded.rx_valid_count,
                rx_invalid_count=excluded.rx_invalid_count,
                last_rx_age_s=excluded.last_rx_age_s,
                esp32_diag_msg=excluded.esp32_diag_msg,
                ros_nodes_json=excluded.ros_nodes_json
            """,
            (
                now,
                int(self.comms['serial_open']),
                int(self.comms['comm_alive']),
                int(self.comms['tc_ok']),
                self.comms['tc_err'],
                int(self.comms['mpu_ok']),
                self.comms['rx_valid_count'],
                self.comms['rx_invalid_count'],
                self.comms['last_rx_age_s'],
                self.comms['esp32_diag_msg'],
                json.dumps(self.comms['ros_nodes']),
            ),
        )

        # Append history row if any telemetry has arrived
        if self.state['raw_temp_c'] is not None or self.state['filtered_temp_c'] is not None:
            self.conn.execute(
                """
                INSERT INTO telemetry (
                    ts, ts_iso, raw_temp_c, filtered_temp_c, pred_1min_c,
                    vib_rms_g, vib_peak_g, anomaly_score, is_anomaly,
                    machine_status, health_class, alarm_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    iso,
                    self.state['raw_temp_c'],
                    self.state['filtered_temp_c'],
                    self.state['pred_1min_c'],
                    self.state['vib_rms_g'],
                    self.state['vib_peak_g'],
                    self.state['anomaly_score'],
                    int(self.state['is_anomaly']),
                    self.state['machine_status'],
                    self.state['health_class'],
                    int(self.state['alarm_active']),
                ),
            )
            self._sample_counter += 1
            if self._sample_counter % 100 == 0:
                self.conn.execute(
                    """
                    DELETE FROM telemetry WHERE id NOT IN (
                        SELECT id FROM telemetry ORDER BY id DESC LIMIT ?
                    )
                    """,
                    (self.max_history_rows,),
                )

        self.conn.commit()

    # ---------------- UI Command Execution ----------------
    def poll_ui_commands(self) -> None:
        cur = self.conn.execute(
            "SELECT id, command, arg FROM ui_commands WHERE status = 'PENDING' ORDER BY id ASC LIMIT 5"
        )
        rows = cur.fetchall()
        for cmd_id, command, arg in rows:
            self.conn.execute(
                "UPDATE ui_commands SET status = 'IN_PROGRESS' WHERE id = ?",
                (cmd_id,),
            )
            self.conn.commit()
            self._dispatch_ui_command(cmd_id, command, arg)

    def _dispatch_ui_command(self, cmd_id: int, command: str, arg: Optional[str]) -> None:
        if command == 'RESET_ALARM':
            if not self.reset_cli.service_is_ready():
                self._finish_cmd(cmd_id, False, 'Service /machine/reset unavailable')
                return
            fut = self.reset_cli.call_async(Trigger.Request())
            fut.add_done_callback(lambda f: self._on_trigger_done(cmd_id, 'RESET', f))
            return

        bool_val = str(arg).lower() == 'true'
        client = None
        if command == 'SIM_SET_COOLANT':
            client = self.coolant_cli
        elif command == 'SIM_SET_CONNECTED':
            client = self.conn_cli
        elif command == 'SIM_SET_HIGH_VIB':
            client = self.vib_fault_cli
        elif command == 'SIM_RESET':
            if not self.sim_reset_cli.service_is_ready():
                self._finish_cmd(cmd_id, False, 'Simulation service unavailable')
                return
            fut = self.sim_reset_cli.call_async(Trigger.Request())
            fut.add_done_callback(lambda f: self._on_trigger_done(cmd_id, 'SIM_RESET', f))
            return

        if client is None:
            self._finish_cmd(cmd_id, False, f'Unknown command: {command}')
            return
        if not client.service_is_ready():
            self._finish_cmd(cmd_id, False, f'Service for {command} unavailable (hardware mode?)')
            return

        fut = client.call_async(SetBool.Request(data=bool_val))
        fut.add_done_callback(lambda f: self._on_trigger_done(cmd_id, command, f))

    def _on_trigger_done(self, cmd_id: int, label: str, future) -> None:
        try:
            res = future.result()
            self._finish_cmd(cmd_id, bool(res.success), str(res.message))
            self.log_event(
                'INFO' if res.success else 'WARNING',
                'UI_COMMAND',
                f'{label}: {res.message}',
            )
        except Exception as exc:
            self._finish_cmd(cmd_id, False, str(exc))

    def _finish_cmd(self, cmd_id: int, ok: bool, message: str) -> None:
        status = 'DONE' if ok else 'REJECTED'
        self.conn.execute(
            'UPDATE ui_commands SET status = ?, result_msg = ? WHERE id = ?',
            (status, message, cmd_id),
        )
        self.conn.commit()

    def destroy_node(self) -> bool:
        try:
            self.conn.close()
        except Exception:
            pass
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = DashboardBridge()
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
