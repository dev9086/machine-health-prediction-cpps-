#!/usr/bin/env python3
"""
Train Isolation Forest (Anomaly Detection) and Random Forest Regressor
(1-5 Minute Temperature Prediction) using scikit-learn.

Supports training on:
  - The clearly labeled synthetic baseline dataset (for initial testing)
  - Real collected ESP32 machine data CSVs recorded via ml/data_collector.py
  - Adaptive ROS 2 SQLite stream exports
"""

import argparse
import json
import os
import sys

_PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from machine_temperature_monitor.ml_trainer import (  # noqa: E402
    ANOMALY_FEATURES,
    PREDICTOR_FEATURES,
    WINDOW_READINGS,
    compute_multicollinearity_vif,
    engineer_features,
    train_all_models,
    train_models_from_dataframe,
)

__all__ = [
    'ANOMALY_FEATURES',
    'PREDICTOR_FEATURES',
    'WINDOW_READINGS',
    'compute_multicollinearity_vif',
    'engineer_features',
    'train_all_models',
    'train_models_from_dataframe',
]


def main():
    base_dir = os.path.dirname(__file__)
    parser = argparse.ArgumentParser(description='Train ML anomaly & predictor models')
    parser.add_argument(
        '--dataset',
        default=os.path.join(base_dir, 'datasets', 'synthetic_baseline_data.csv'),
        help='Input CSV dataset path',
    )
    parser.add_argument(
        '--model-dir',
        default=os.path.join(base_dir, 'models'),
        help='Directory to write .joblib models',
    )
    parser.add_argument(
        '--source',
        default='SYNTHETIC_BASELINE',
        choices=['SYNTHETIC_BASELINE', 'REAL_ESP32_DATA', 'ADAPTIVE_ROS2_STREAM'],
        help='Explicit training data provenance tag',
    )
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(
            f'Dataset not found: {args.dataset}. Run generate_synthetic_data.py first.'
        )

    metadata, meta_path = train_all_models(
        dataset_path=args.dataset,
        model_dir=args.model_dir,
        data_source_label=args.source,
    )
    print(f'Models saved successfully. Metadata written to {meta_path}')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
