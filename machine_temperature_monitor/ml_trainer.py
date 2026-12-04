#!/usr/bin/env python3
"""
Core ML Training & Evaluation Engine (ROS 2 Package Module).

Provides 10-reading sliding-window feature engineering, Isolation Forest anomaly
detection, Multi-Output Random Forest temperature forecasting (+1/+3/+5 min),
multicollinearity (VIF) diagnostics, and atomic model persistence so both CLI
scripts (ml/train_models.py) and live ROS 2 adaptive retraining share the exact
same implementation.
"""

from datetime import datetime, timezone
import json
import os
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


WINDOW_READINGS = 10

ANOMALY_FEATURES = [
    'temp_c',
    'temp_avg_10',
    'temp_rms_10',
    'dT_dt_10s',
    'temp_std_30s',
    'vib_rms_g',
    'vib_avg_10',
    'vib_rms_10',
    'vib_peak_g',
    'vib_std_10s',
    'gyro_rms_dps',
]

PREDICTOR_FEATURES = [
    'temp_c',
    'temp_avg_10',
    'temp_rms_10',
    'temp_std_10',
    'temp_lag_10s',
    'temp_lag_30s',
    'temp_lag_60s',
    'dT_dt_10s',
    'dT_dt_30s',
    'temp_mean_30s',
    'temp_std_30s',
    'vib_rms_10',
    'vib_avg_10',
]


def engineer_features(
    df: pd.DataFrame,
    window_size: int = WINDOW_READINGS,
) -> pd.DataFrame:
    """
    Engineer 10-reading sliding-window RMS/average features plus rolling and lag
    features assuming uniform 1 Hz sampling (or resampled to 1 Hz).
    """
    work = df.copy().sort_values('elapsed_sec').reset_index(drop=True)

    # 10-reading sliding-window preprocessing (RMS, Average, Std Dev)
    work['temp_avg_10'] = work['temp_c'].rolling(window=window_size, min_periods=1).mean()
    work['temp_rms_10'] = np.sqrt(
        (work['temp_c'] ** 2).rolling(window=window_size, min_periods=1).mean()
    )
    work['temp_std_10'] = (
        work['temp_c'].rolling(window=window_size, min_periods=1).std().fillna(0.0)
    )

    work['vib_avg_10'] = work['vib_rms_g'].rolling(window=window_size, min_periods=1).mean()
    work['vib_rms_10'] = np.sqrt(
        (work['vib_rms_g'] ** 2).rolling(window=window_size, min_periods=1).mean()
    )
    work['vib_std_10s'] = (
        work['vib_rms_g'].rolling(window=window_size, min_periods=1).std().fillna(0.0)
    )

    work['temp_lag_10s'] = work['temp_c'].shift(10).bfill()
    work['temp_lag_30s'] = work['temp_c'].shift(30).bfill()
    work['temp_lag_60s'] = work['temp_c'].shift(60).bfill()

    work['dT_dt_10s'] = (work['temp_c'] - work['temp_lag_10s']) / 10.0
    work['dT_dt_30s'] = (work['temp_c'] - work['temp_lag_30s']) / 30.0

    work['temp_mean_30s'] = work['temp_c'].rolling(window=30, min_periods=1).mean()
    work['temp_std_30s'] = work['temp_c'].rolling(window=30, min_periods=1).std().fillna(0.0)

    # Prediction targets: +1 min (60s), +3 min (180s), +5 min (300s)
    work['target_1m'] = work['temp_c'].shift(-60)
    work['target_3m'] = work['temp_c'].shift(-180)
    work['target_5m'] = work['temp_c'].shift(-300)

    return work


def compute_multicollinearity_vif(
    df: pd.DataFrame,
    features: List[str],
) -> Dict[str, object]:
    """Compute Variance Inflation Factor (VIF) and high-correlation pairs for X."""
    X = df[features].to_numpy(dtype=float)
    X_std = StandardScaler().fit_transform(X)
    vif_map: Dict[str, float] = {}
    for idx, feat in enumerate(features):
        y_j = X_std[:, idx]
        X_other = np.delete(X_std, idx, axis=1)
        if np.std(y_j) < 1e-9:
            vif_map[feat] = 1.0
            continue
        reg = LinearRegression().fit(X_other, y_j)
        r2_j = float(reg.score(X_other, y_j))
        vif_val = 1.0 / max(1.0 - r2_j, 1e-6)
        vif_map[feat] = round(min(vif_val, 1e6), 2)

    corr_df = df[features].corr().abs()
    high_corr_pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            c_val = float(corr_df.iloc[i, j])
            if np.isfinite(c_val) and c_val >= 0.9:
                high_corr_pairs.append({
                    'feature_a': features[i],
                    'feature_b': features[j],
                    'abs_pearson_r': round(c_val, 4),
                })

    return {
        'vif': vif_map,
        'high_correlation_pairs_ge_0_9': high_corr_pairs,
        'note': (
            'High VIF (>10) is expected among rolling temperature windows and lags '
            '(temp_c, temp_avg_10, temp_rms_10, temp_lag_10s). Tree ensembles '
            '(RandomForestRegressor & IsolationForest) are invariant to collinearity '
            'for predictive accuracy, unlike OLS linear regression.'
        ),
    }


def _evaluate_horizon(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    abs_err = np.abs(y_true - y_pred)
    mape = float(np.mean(abs_err / np.maximum(np.abs(y_true), 1e-6)) * 100.0)
    within_1c = float(np.mean(abs_err <= 1.0) * 100.0)
    within_2c = float(np.mean(abs_err <= 2.0) * 100.0)
    return {
        'mae_c': round(mae, 4),
        'rmse_c': round(rmse, 4),
        'r2': round(r2, 4),
        'mape_pct': round(mape, 4),
        'accuracy_100_minus_mape_pct': round(max(0.0, 100.0 - mape), 2),
        'within_1c_pct': round(within_1c, 2),
        'within_2c_pct': round(within_2c, 2),
    }


def _atomic_joblib_dump(obj: object, target_path: str) -> None:
    tmp_path = f'{target_path}.tmp'
    joblib.dump(obj, tmp_path)
    os.replace(tmp_path, target_path)


def train_models_from_dataframe(
    raw_df: pd.DataFrame,
    model_dir: str,
    data_source_label: str = 'SYNTHETIC_BASELINE',
    dataset_name: str = 'in_memory_dataframe',
) -> Tuple[Pipeline, Pipeline, dict, str]:
    """
    Train IsolationForest and Multi-Output RandomForestRegressor from a raw
    DataFrame, evaluate accuracy & VIF, and atomically persist .joblib artifacts.
    """
    feat_df = engineer_features(raw_df)

    # 1. Train Isolation Forest on normal baseline rows if 'is_abnormal' exists
    if 'is_abnormal' in feat_df.columns:
        normal_df = feat_df[feat_df['is_abnormal'] == 0]
        if len(normal_df) < 50:
            normal_df = feat_df
    else:
        normal_df = feat_df

    X_anom_train = normal_df[ANOMALY_FEATURES].to_numpy(dtype=float)
    anomaly_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', IsolationForest(
            n_estimators=150,
            contamination=0.015,
            random_state=42,
        )),
    ])
    anomaly_pipeline.fit(X_anom_train)

    # Evaluate Isolation Forest against ground-truth abnormality labels if available
    anomaly_metrics: Dict[str, object] = {}
    if 'is_abnormal' in feat_df.columns and feat_df['is_abnormal'].nunique() > 1:
        X_anom_all = feat_df[ANOMALY_FEATURES].to_numpy(dtype=float)
        y_anom_true = feat_df['is_abnormal'].to_numpy(dtype=int)
        y_anom_pred = (anomaly_pipeline.predict(X_anom_all) == -1).astype(int)
        anom_scores = -anomaly_pipeline.decision_function(X_anom_all)
        tn, fp, fn, tp = confusion_matrix(y_anom_true, y_anom_pred, labels=[0, 1]).ravel()
        anomaly_metrics = {
            'accuracy_pct': round(float(accuracy_score(y_anom_true, y_anom_pred)) * 100.0, 2),
            'precision': round(float(precision_score(y_anom_true, y_anom_pred, zero_division=0)), 4),
            'recall': round(float(recall_score(y_anom_true, y_anom_pred, zero_division=0)), 4),
            'f1_score': round(float(f1_score(y_anom_true, y_anom_pred, zero_division=0)), 4),
            'roc_auc': round(float(roc_auc_score(y_anom_true, anom_scores)), 4),
            'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
        }

    # 2. Train Multi-Output Random Forest Regressor for 1, 3, 5 minute ahead prediction
    reg_df = feat_df.dropna(subset=['target_1m', 'target_3m', 'target_5m']).reset_index(drop=True)
    if len(reg_df) < 10:
        raise ValueError(
            f'Need at least 310 samples for 5-minute horizon training (got {len(raw_df)} rows).'
        )

    X_reg = reg_df[PREDICTOR_FEATURES].to_numpy(dtype=float)
    y_reg = reg_df[['target_1m', 'target_3m', 'target_5m']].to_numpy(dtype=float)

    # Time-ordered 80/20 split (no shuffling to avoid temporal leakage)
    split_idx = max(5, int(len(X_reg) * 0.8))
    if split_idx >= len(X_reg):
        split_idx = len(X_reg) - 2
    X_train, X_test = X_reg[:split_idx], X_reg[split_idx:]
    y_train, y_test = y_reg[:split_idx], y_reg[split_idx:]

    def _build_reg_pipeline() -> Pipeline:
        return Pipeline([
            ('scaler', StandardScaler()),
            ('model', RandomForestRegressor(
                n_estimators=100,
                max_depth=12,
                min_samples_leaf=4,
                random_state=42,
                n_jobs=-1,
            )),
        ])

    reg_pipeline = _build_reg_pipeline()
    reg_pipeline.fit(X_train, y_train)
    y_pred = reg_pipeline.predict(X_test)

    eval_1m = _evaluate_horizon(y_test[:, 0], y_pred[:, 0])
    eval_3m = _evaluate_horizon(y_test[:, 1], y_pred[:, 1])
    eval_5m = _evaluate_horizon(y_test[:, 2], y_pred[:, 2])

    # 5-fold TimeSeriesSplit cross-validation for temporal generalization check
    cv_maes_1m: List[float] = []
    cv_r2s_1m: List[float] = []
    if len(X_reg) >= 120:
        tscv = TimeSeriesSplit(n_splits=5)
        for tr_idx, va_idx in tscv.split(X_reg):
            cv_pipe = _build_reg_pipeline()
            cv_pipe.fit(X_reg[tr_idx], y_reg[tr_idx])
            cv_pred = cv_pipe.predict(X_reg[va_idx])
            cv_maes_1m.append(float(mean_absolute_error(y_reg[va_idx, 0], cv_pred[:, 0])))
            cv_r2s_1m.append(float(r2_score(y_reg[va_idx, 0], cv_pred[:, 0])))

    multicollinearity = compute_multicollinearity_vif(reg_df, PREDICTOR_FEATURES)

    os.makedirs(model_dir, exist_ok=True)
    anom_path = os.path.join(model_dir, 'anomaly_model.joblib')
    pred_path = os.path.join(model_dir, 'temp_predictor.joblib')
    meta_path = os.path.join(model_dir, 'model_metadata.json')

    _atomic_joblib_dump(anomaly_pipeline, anom_path)
    _atomic_joblib_dump(reg_pipeline, pred_path)

    metadata = {
        'trained_at_utc': datetime.now(timezone.utc).isoformat(),
        'data_source': data_source_label,
        'dataset_file': dataset_name,
        'total_samples': int(len(raw_df)),
        'window_readings': WINDOW_READINGS,
        'train_samples': int(len(X_train)),
        'test_samples': int(len(X_test)),
        'validation_method': 'Time-ordered 80/20 holdout split + 5-fold TimeSeriesSplit CV',
        'anomaly_features': ANOMALY_FEATURES,
        'predictor_features': PREDICTOR_FEATURES,
        'targets': ['target_1m (+60s)', 'target_3m (+180s)', 'target_5m (+300s)'],
        'metrics': {
            'mae_1min_c': eval_1m['mae_c'],
            'mae_3min_c': eval_3m['mae_c'],
            'mae_5min_c': eval_5m['mae_c'],
            'rmse_1min_c': eval_1m['rmse_c'],
            'rmse_3min_c': eval_3m['rmse_c'],
            'rmse_5min_c': eval_5m['rmse_c'],
            'r2_1min': eval_1m['r2'],
            'r2_3min': eval_3m['r2'],
            'r2_5min': eval_5m['r2'],
            'horizon_1min': eval_1m,
            'horizon_3min': eval_3m,
            'horizon_5min': eval_5m,
            'cv_5fold_mae_1min_c': round(float(np.mean(cv_maes_1m)), 4) if cv_maes_1m else None,
            'cv_5fold_r2_1min': round(float(np.mean(cv_r2s_1m)), 4) if cv_r2s_1m else None,
            'anomaly_detection': anomaly_metrics,
        },
        'multicollinearity': multicollinearity,
        'limitations': (
            'When trained on SYNTHETIC_BASELINE data, predictions reflect simulated '
            'thermal equations and must be retrained on real ESP32 machine data '
            'before production deployment. Temperature-only signals cannot diagnose '
            'mechanical faults reliably; vibration + thermal features are analyzed together.'
        ),
    }

    tmp_meta = f'{meta_path}.tmp'
    with open(tmp_meta, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    os.replace(tmp_meta, meta_path)

    return anomaly_pipeline, reg_pipeline, metadata, meta_path


def train_all_models(
    dataset_path: str,
    model_dir: str,
    data_source_label: str = 'SYNTHETIC_BASELINE',
) -> Tuple[dict, str]:
    raw_df = pd.read_csv(dataset_path)
    _, _, metadata, meta_path = train_models_from_dataframe(
        raw_df=raw_df,
        model_dir=model_dir,
        data_source_label=data_source_label,
        dataset_name=os.path.basename(dataset_path),
    )
    return metadata, meta_path
