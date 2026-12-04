"""Unit tests for Stage 6: Vibration monitoring and ML pipeline."""

import json
import math
import os
import sqlite3
import tempfile

import pytest
import rclpy
from rclpy.parameter import Parameter
from sensor_msgs.msg import Temperature
from std_msgs.msg import Float32MultiArray, String

from machine_temperature_monitor.adaptive_trainer import AdaptiveRetrainManager
from machine_temperature_monitor.ml_prediction_node import (
    MlPredictionNode,
    classify_machine_health,
)
from machine_temperature_monitor.vibration_monitor import (
    VibrationMonitor,
    classify_vibration,
)


def test_vibration_classification():
    assert classify_vibration(0.03, 0.08) == 'NORMAL'
    assert classify_vibration(0.18, 0.30) == 'WARNING'
    assert classify_vibration(0.40, 0.50) == 'CRITICAL'
    assert classify_vibration(0.10, 0.80) == 'CRITICAL'


def test_vibration_monitor_window_stats(rclpy_init):
    node = VibrationMonitor()
    for rms, peak, gyro in [(0.04, 0.09, 1.0), (0.06, 0.12, 1.4)]:
        msg = Float32MultiArray()
        msg.data = [rms, peak, gyro]
        node.on_features(msg)

    assert node.vib_status == 'NORMAL'
    stats = node.compute_window_stats()
    assert abs(stats['rolling_mean_g'] - 0.05) < 1e-5
    assert abs(stats['rolling_peak_g'] - 0.12) < 1e-5
    assert stats['crest_factor'] > 2.0

    # Inject abnormal vibration
    high_msg = Float32MultiArray()
    high_msg.data = [0.22, 0.45, 5.5]
    node.on_features(high_msg)
    assert node.vib_status == 'WARNING'

    node.destroy_node()


def test_machine_health_classification():
    assert classify_machine_health(70.0, 'NORMAL', 'NORMAL', 71.0, False) == 'NORMAL'
    assert classify_machine_health(76.0, 'NORMAL', 'NORMAL', 76.5, False) == 'WARNING'
    assert classify_machine_health(72.0, 'NORMAL', 'WARNING', 73.0, False) == 'WARNING'
    assert classify_machine_health(72.0, 'NORMAL', 'NORMAL', 81.0, False) == 'WARNING'
    assert classify_machine_health(72.0, 'NORMAL', 'NORMAL', 73.0, True) == 'ANOMALOUS'
    assert classify_machine_health(80.5, 'ALARM', 'NORMAL', 81.0, True) == 'CRITICAL'
    assert classify_machine_health(70.0, 'STALE', 'NORMAL', None, False) == 'CRITICAL'


def test_synthetic_data_and_model_training():
    import sys
    pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)

    from ml.generate_synthetic_data import generate_synthetic_timeseries
    from ml.train_models import train_all_models

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, 'synth.csv')
        model_dir = os.path.join(tmpdir, 'models')

        df = generate_synthetic_timeseries(duration_minutes=15, sample_hz=1.0, seed=7)
        assert len(df) == 900
        assert (df['data_source'] == 'SYNTHETIC_SIMULATED_NOT_REAL').all()
        df.to_csv(csv_path, index=False)

        metadata, meta_path = train_all_models(
            dataset_path=csv_path,
            model_dir=model_dir,
            data_source_label='SYNTHETIC_BASELINE',
        )
        assert metadata['data_source'] == 'SYNTHETIC_BASELINE'
        assert metadata['window_readings'] == 10
        assert 'horizon_1min' in metadata['metrics']
        assert 'r2' in metadata['metrics']['horizon_1min']
        assert 'multicollinearity' in metadata
        assert 'vif' in metadata['multicollinearity']
        assert os.path.exists(meta_path)
        assert os.path.exists(os.path.join(model_dir, 'anomaly_model.joblib'))
        assert os.path.exists(os.path.join(model_dir, 'temp_predictor.joblib'))


def test_ml_prediction_node_window10_rms_and_avg(rclpy_init):
    with tempfile.TemporaryDirectory() as tmpdir:
        node = MlPredictionNode(
            parameter_overrides=[
                Parameter('adaptive_retrain_enabled', Parameter.Type.BOOL, False),
                Parameter('model_dir', Parameter.Type.STRING, tmpdir),
            ]
        )
        temps = [60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0, 67.0, 68.0, 69.0]
        vibs = [0.02, 0.04, 0.06, 0.08, 0.10, 0.02, 0.04, 0.06, 0.08, 0.10]

        for t_val, v_val in zip(temps, vibs):
            t_msg = Temperature()
            t_msg.temperature = t_val
            node.on_filtered_temp(t_msg)

            v_msg = String()
            v_msg.data = json.dumps({
                'vib_status': 'NORMAL',
                'vib_rms_g': v_val,
                'vib_peak_g': v_val * 2.5,
                'gyro_rms_dps': v_val * 25.0,
            })
            node.on_vib_summary(v_msg)

        node.temp_history.append(temps[-1])
        node.vib_history.append(vibs[-1])
        x_anom, x_pred, _, w10 = node._build_features()

        expected_temp_avg = sum(temps) / 10.0
        expected_temp_rms = math.sqrt(sum(x * x for x in temps) / 10.0)
        expected_vib_avg = sum(vibs) / 10.0
        expected_vib_rms = math.sqrt(sum(x * x for x in vibs) / 10.0)

        assert len(node.temp_window_10) == 10
        assert len(node.vib_window_10) == 10
        assert abs(w10['temp_avg_10'] - expected_temp_avg) < 1e-6
        assert abs(w10['temp_rms_10'] - expected_temp_rms) < 1e-6
        assert abs(w10['vib_avg_10'] - expected_vib_avg) < 1e-6
        assert abs(w10['vib_rms_10'] - expected_vib_rms) < 1e-6
        assert x_anom.shape == (1, 11)
        assert x_pred.shape == (1, 13)

        node.destroy_node()


def test_adaptive_sqlite_retrain_on_limit():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, 'adaptive_buffer.db')
        model_dir = os.path.join(tmpdir, 'models')
        swapped = []

        def on_updated(anom_model, pred_model, meta, source):
            swapped.append((anom_model, pred_model, meta, source))

        mgr = AdaptiveRetrainManager(
            db_path=db_path,
            model_dir=model_dir,
            retrain_sample_limit=350,
            max_window_rows=500,
            min_total_rows=320,
            on_models_updated=on_updated,
        )

        # Stream 349 readings: threshold not yet reached
        for i in range(349):
            is_abn = 1 if (250 <= i < 290) else 0
            vib = 0.30 if is_abn else 0.035 + 0.005 * math.sin(i * 0.1)
            temp = 60.0 + 0.05 * (i % 120)
            triggered = mgr.record_reading(
                temp_c=temp,
                vib_rms_g=vib,
                vib_peak_g=vib * 2.5,
                gyro_rms_dps=vib * 25.0,
                machine_status='ALARM' if is_abn else 'NORMAL',
                is_abnormal=is_abn,
                elapsed_sec=float(i),
                blocking_retrain=True,
            )
            assert triggered is False

        assert mgr.retrain_count == 0
        assert mgr.total_readings == 349
        assert mgr.pending_retrain == 349

        # 350th reading hits limit -> triggers automatic adaptive retrain
        triggered = mgr.record_reading(
            temp_c=65.0,
            vib_rms_g=0.04,
            vib_peak_g=0.10,
            gyro_rms_dps=1.0,
            machine_status='NORMAL',
            is_abnormal=0,
            elapsed_sec=349.0,
            blocking_retrain=True,
        )
        assert triggered is True
        assert mgr.retrain_count == 1
        assert mgr.total_readings == 350
        assert mgr.pending_retrain == 0
        assert len(swapped) == 1
        assert swapped[0][3] == 'ADAPTIVE_ROS2_STREAM'
        assert os.path.exists(os.path.join(model_dir, 'anomaly_model.joblib'))
        assert os.path.exists(os.path.join(model_dir, 'temp_predictor.joblib'))
        assert os.path.exists(os.path.join(model_dir, 'model_metadata.json'))

        conn = sqlite3.connect(db_path)
        hist_count = conn.execute('SELECT COUNT(*) FROM retrain_history').fetchone()[0]
        untrained = conn.execute(
            'SELECT COUNT(*) FROM training_readings WHERE trained_flag = 0'
        ).fetchone()[0]
        conn.close()
        assert hist_count == 1
        assert untrained == 0

        mgr.close()
