#!/usr/bin/env python3
"""
Adaptive SQLite Buffer & Continuous Retraining Manager.

Stores incoming live ROS 2 machine telemetry into a SQLite WAL database and
automatically triggers model retraining once a configurable reading threshold
(`retrain_sample_limit`) is reached, enabling continuous online adaptation to
live sensor dynamics.
"""

from datetime import datetime, timezone
import os
import sqlite3
import threading
import time
from typing import Callable, Dict, Optional

import pandas as pd

from machine_temperature_monitor.ml_trainer import train_models_from_dataframe


TRAINING_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS training_readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    ts_iso TEXT NOT NULL,
    elapsed_sec REAL NOT NULL,
    temp_c REAL NOT NULL,
    vib_rms_g REAL NOT NULL,
    vib_peak_g REAL NOT NULL,
    gyro_rms_dps REAL NOT NULL,
    machine_status TEXT NOT NULL,
    is_abnormal INTEGER NOT NULL,
    trained_flag INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS retrain_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    retrained_at_iso TEXT NOT NULL,
    trigger_pending_count INTEGER NOT NULL,
    total_db_rows INTEGER NOT NULL,
    window_rows_used INTEGER NOT NULL,
    mae_1min_c REAL,
    mae_3min_c REAL,
    mae_5min_c REAL,
    r2_1min REAL,
    anomaly_accuracy_pct REAL,
    model_source TEXT NOT NULL
);
"""


class AdaptiveRetrainManager:
    """Manages SQLite telemetry buffering and threshold-triggered ML retraining."""

    def __init__(
        self,
        db_path: str,
        model_dir: str,
        retrain_sample_limit: int = 500,
        max_window_rows: int = 3600,
        min_total_rows: int = 320,
        on_models_updated: Optional[Callable[[object, object, dict, str], None]] = None,
        logger=None,
    ):
        self.db_path = os.path.abspath(os.path.expanduser(db_path))
        self.model_dir = model_dir
        self.retrain_sample_limit = max(10, int(retrain_sample_limit))
        self.max_window_rows = max(self.retrain_sample_limit, int(max_window_rows))
        self.min_total_rows = max(320, int(min_total_rows))
        self.on_models_updated = on_models_updated
        self.logger = logger

        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._db_lock = threading.Lock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.executescript(TRAINING_SCHEMA_SQL)
        self.conn.commit()

        self._start_ts = time.monotonic()
        self._retrain_thread: Optional[threading.Thread] = None
        self._retraining_in_progress = False
        self.retrain_count = self._query_retrain_count()
        self.last_retrain_summary: Optional[Dict[str, object]] = None
        self.total_readings, self.pending_retrain = self._query_counts()

    def _log_info(self, msg: str) -> None:
        if self.logger is not None:
            self.logger.info(msg)

    def _log_error(self, msg: str) -> None:
        if self.logger is not None:
            self.logger.error(msg)

    def _query_retrain_count(self) -> int:
        with self._db_lock:
            row = self.conn.execute('SELECT COUNT(*) FROM retrain_history').fetchone()
            return int(row[0]) if row else 0

    def _query_counts(self) -> tuple:
        with self._db_lock:
            total = self.conn.execute('SELECT COUNT(*) FROM training_readings').fetchone()[0]
            pending = self.conn.execute(
                'SELECT COUNT(*) FROM training_readings WHERE trained_flag = 0'
            ).fetchone()[0]
            return int(total), int(pending)

    def record_reading(
        self,
        temp_c: float,
        vib_rms_g: float,
        vib_peak_g: float,
        gyro_rms_dps: float,
        machine_status: str,
        is_abnormal: int,
        elapsed_sec: Optional[float] = None,
        auto_trigger: bool = True,
        blocking_retrain: bool = False,
    ) -> bool:
        """
        Persist one live reading into SQLite and trigger adaptive retraining
        once pending readings reach `retrain_sample_limit` (and min_total_rows).
        Returns True if a retrain cycle was triggered.
        """
        now_ts = time.time()
        now_iso = datetime.now(timezone.utc).isoformat()
        el = float(elapsed_sec) if elapsed_sec is not None else (time.monotonic() - self._start_ts)

        with self._db_lock:
            self.conn.execute(
                """
                INSERT INTO training_readings (
                    ts, ts_iso, elapsed_sec, temp_c, vib_rms_g, vib_peak_g,
                    gyro_rms_dps, machine_status, is_abnormal, trained_flag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    now_ts,
                    now_iso,
                    el,
                    float(temp_c),
                    float(vib_rms_g),
                    float(vib_peak_g),
                    float(gyro_rms_dps),
                    str(machine_status),
                    int(is_abnormal),
                ),
            )
            self.conn.commit()

        self.total_readings, self.pending_retrain = self._query_counts()

        if (
            auto_trigger
            and not self._retraining_in_progress
            and self.pending_retrain >= self.retrain_sample_limit
            and self.total_readings >= self.min_total_rows
        ):
            return self.trigger_retrain(blocking=blocking_retrain)
        return False

    def trigger_retrain(self, blocking: bool = False) -> bool:
        """Launch adaptive model retraining from the rolling SQLite database window."""
        if self._retraining_in_progress:
            return False

        total, pending = self._query_counts()
        if total < self.min_total_rows:
            return False

        self._retraining_in_progress = True
        if blocking:
            self._run_retrain_job(trigger_pending=pending)
            return True

        self._retrain_thread = threading.Thread(
            target=self._run_retrain_job,
            kwargs={'trigger_pending': pending},
            daemon=True,
        )
        self._retrain_thread.start()
        return True

    def _run_retrain_job(self, trigger_pending: int) -> None:
        try:
            with self._db_lock:
                rows = self.conn.execute(
                    """
                    SELECT id, temp_c, vib_rms_g, vib_peak_g, gyro_rms_dps, is_abnormal
                    FROM (
                        SELECT id, temp_c, vib_rms_g, vib_peak_g, gyro_rms_dps, is_abnormal
                        FROM training_readings
                        ORDER BY id DESC
                        LIMIT ?
                    ) sub
                    ORDER BY id ASC
                    """,
                    (self.max_window_rows,),
                ).fetchall()

            if len(rows) < self.min_total_rows:
                return

            max_id_used = int(rows[-1][0])
            df = pd.DataFrame(rows, columns=[
                'id', 'temp_c', 'vib_rms_g', 'vib_peak_g', 'gyro_rms_dps', 'is_abnormal',
            ])
            # Monotonic 1 Hz grid index for lag & horizon alignment
            df['elapsed_sec'] = [float(i) for i in range(len(df))]

            self._log_info(
                f'Adaptive retrain started: pending={trigger_pending}, '
                f'window_rows={len(df)}, total_db_rows={self.total_readings}'
            )

            anom_pipe, reg_pipe, metadata, _ = train_models_from_dataframe(
                raw_df=df,
                model_dir=self.model_dir,
                data_source_label='ADAPTIVE_ROS2_STREAM',
                dataset_name=os.path.basename(self.db_path),
            )

            with self._db_lock:
                self.conn.execute(
                    'UPDATE training_readings SET trained_flag = 1 WHERE id <= ?',
                    (max_id_used,),
                )
                metrics = metadata.get('metrics', {})
                anom_metrics = metrics.get('anomaly_detection', {})
                now_iso = datetime.now(timezone.utc).isoformat()
                self.conn.execute(
                    """
                    INSERT INTO retrain_history (
                        retrained_at_iso, trigger_pending_count, total_db_rows,
                        window_rows_used, mae_1min_c, mae_3min_c, mae_5min_c,
                        r2_1min, anomaly_accuracy_pct, model_source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now_iso,
                        int(trigger_pending),
                        int(self.total_readings),
                        int(len(df)),
                        metrics.get('mae_1min_c'),
                        metrics.get('mae_3min_c'),
                        metrics.get('mae_5min_c'),
                        metrics.get('r2_1min'),
                        anom_metrics.get('accuracy_pct'),
                        'ADAPTIVE_ROS2_STREAM',
                    ),
                )
                self.conn.commit()

            self.retrain_count = self._query_retrain_count()
            self.total_readings, self.pending_retrain = self._query_counts()
            self.last_retrain_summary = {
                'retrained_at_iso': now_iso,
                'window_rows_used': int(len(df)),
                'mae_1min_c': metrics.get('mae_1min_c'),
                'r2_1min': metrics.get('r2_1min'),
                'anomaly_accuracy_pct': anom_metrics.get('accuracy_pct'),
            }

            if self.on_models_updated is not None:
                self.on_models_updated(
                    anom_pipe, reg_pipe, metadata, 'ADAPTIVE_ROS2_STREAM'
                )

            self._log_info(
                f'Adaptive retrain #{self.retrain_count} complete: '
                f'MAE_1m={metrics.get("mae_1min_c")}C, R2_1m={metrics.get("r2_1min")}, '
                f'rows_used={len(df)}'
            )
        except Exception as exc:
            self._log_error(f'Adaptive retrain failed: {exc}')
        finally:
            self._retraining_in_progress = False

    def status_dict(self) -> Dict[str, object]:
        return {
            'db_total_readings': self.total_readings,
            'db_pending_retrain': self.pending_retrain,
            'retrain_sample_limit': self.retrain_sample_limit,
            'retrain_count': self.retrain_count,
            'retraining_in_progress': self._retraining_in_progress,
        }

    def close(self) -> None:
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            self._retrain_thread.join(timeout=5.0)
        with self._db_lock:
            self.conn.close()
