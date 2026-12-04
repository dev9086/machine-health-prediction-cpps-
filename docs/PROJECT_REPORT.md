# Detailed Project Report: Machine Temperature Monitoring and Predictive Maintenance

## 1. Purpose and scope

This project is a ROS 2 machine-health monitoring prototype that combines temperature and vibration sensing, deterministic safety rules, machine-learning estimates, operator controls, and a live dashboard. It can run with a simulated sensor stream or with an ESP32 connected to a thermocouple and an IMU.

The report explains the implementation found in this repository. It distinguishes:

1. **Sensor readings**: temperature and vibration measurements before ROS-side processing.
2. **Signal processing**: temperature EMA filtering and vibration statistics.
3. **ML features (`X`)**: columns constructed from current and historical readings.
4. **ML targets (`Y`)**: temperatures that the forecasting model is trained to estimate in the future.
5. **Application outputs**: alarm state, anomaly flag, health class, predictions, and actuator commands.

> **Important limitation:** This is a prototype, not a certified machine-safety controller. A software status or model prediction must not replace an independently engineered industrial safety interlock.

### Sources used

The main implementation references are [temperature_monitor.py](../machine_temperature_monitor/temperature_monitor.py), [vibration_monitor.py](../machine_temperature_monitor/vibration_monitor.py), [ml_trainer.py](../machine_temperature_monitor/ml_trainer.py), [ml_prediction_node.py](../machine_temperature_monitor/ml_prediction_node.py), [esp32_serial_bridge.py](../machine_temperature_monitor/esp32_serial_bridge.py), and [the ESP32 firmware](../firmware/esp32_machine_monitor/esp32_machine_monitor.ino). Hardware details are in [ARCHITECTURE_AND_WIRING.md](./ARCHITECTURE_AND_WIRING.md), and ML data limitations are in [the ML README](../ml/README.md).

## 2. Executive summary

- **Temperature sensor:** A K-type thermocouple is read by a MAX6675 module. The ESP32 converts its digital reading into degrees Celsius and sends it over USB serial as JSON Lines.
- **Vibration sensor:** An MPU6050 measures acceleration and angular velocity. Firmware removes the slow gravity baseline and calculates vibration RMS and peak values.
- **ROS 2:** Nodes pass typed sensor and state messages over topics. The main temperature node filters temperature, detects stale data, and applies 80 °C / 75 °C hysteresis.
- **Machine learning:** An `IsolationForest` detects unusual combined temperature/vibration patterns. A multi-output `RandomForestRegressor` forecasts temperature at +1, +3, and +5 minutes. Health labels are rule-based combinations of these signals; there is no separate trained health-classification model.
- **Dashboard:** A ROS-to-SQLite bridge stores a live state and history; the Streamlit/Plotly dashboard reads that data and submits operator commands through a database queue.
- **Data warning:** Synthetic data is explicitly marked as simulated. The repository ignores generated datasets and trained model files, so a fresh clone may need to generate/train artifacts or use heuristic fallbacks before model predictions are available.

## 3. Top-level system architecture

```mermaid
flowchart LR
    subgraph Inputs
        SIM["Simulation sensor node"]
        TC["K-type thermocouple"]
        IMU["MPU6050 IMU"]
        ESP["ESP32 firmware"]
    end

    TC --> ESP
    IMU --> ESP
    ESP -->|"USB serial / JSONL"| BR["ESP32 serial bridge"]
    SIM -. "simulation mode instead" .-> RAW["/machine/temperature"]
    BR --> RAW
    BR --> VIB["/machine/vibration + vibration_features"]

    RAW --> TM["Temperature monitor<br/>EMA + thresholds + stale watchdog"]
    VIB --> VM["Vibration monitor<br/>rolling statistics + alert"]
    TM -->|"filtered temperature"| ML["ML prediction node"]
    VM -->|"vibration summary"| ML
    TM --> ACT["Actuator controller"]
    VM --> ACT
    ML -->|"health + anomaly + forecast"| ACT
    ACT -->|"JSON actuator command"| BR
    ACT --> HW["ESP32 LEDs / buzzer / fan status"]

    TM --> DBB["Dashboard bridge"]
    VM --> DBB
    ML --> DBB
    BR --> DBB
    ACT --> DBB
    DBB --> DB["SQLite WAL database"]
    DB --> UI["Streamlit + Plotly dashboard"]
    UI -->|"queued reset / simulation command"| DBB
```

In hardware mode, the ESP32 is the source of the sensor stream. In simulation mode, the ROS 2 `temperature_sensor` node publishes simulated measurements directly, and can optionally publish simulated vibration. These are alternative input paths; they should not both publish the same temperature topic during one run.

## 4. Operating modes and data sources

| Mode | Temperature source | Vibration source | What it is useful for |
|---|---|---|---|
| Simulation launch | ROS 2 `temperature_sensor` node | Optional simulated IMU/features | Demonstrations, fault injection, development without an ESP32 |
| Hardware launch | MAX6675 + K-type thermocouple via ESP32 serial bridge | MPU6050 via ESP32 serial bridge | Capturing actual sensor streams, subject to correct wiring/calibration |
| Synthetic ML baseline | CSV generated by `ml/generate_synthetic_data.py` | Simulated values generated by the same script | Testing the ML training pipeline; **not** a real machine dataset |
| Real-data training | CSV written by `ml_data_collector` | Features from the live ROS stream | Retraining using operator-labelled machine runs |
| Adaptive training | SQLite buffer used by the ML node | Features from the running stream | Threshold-triggered batch retraining; it is not incremental/online estimator updating |

The simulation launch configures the physics model with a nominal starting temperature of 70 °C, a 10 Hz publication rate, noise standard deviation of 0.15 °C, and simulated vibration enabled. In its physics mode, heat input depends on spindle RPM and cooling removes heat according to a simplified model. See [temperature_sensor.py](../machine_temperature_monitor/temperature_sensor.py) and [simulation_params.yaml](../config/simulation_params.yaml).

## 5. Hardware and raw measurements

### 5.1 Main hardware

| Component | Measurement or role | Interface |
|---|---|---|
| ESP32 DevKit V1 | Reads sensors, emits telemetry, drives local indicators | USB serial to the computer |
| MAX6675 + K-type thermocouple | Machine surface temperature | Bit-banged SPI on GPIO 18/5/19 |
| MPU6050 (6-axis IMU) | 3-axis acceleration and 3-axis angular velocity | I²C on GPIO 21/22 |
| Green / yellow / red LEDs | Local normal, warning/link-loss, and critical indications | GPIO 25/26/27 with current-limiting resistors |
| Active buzzer | Audible alert | GPIO 14 through a transistor driver |
| Reset button | Local reset request | GPIO 13 with internal pull-up; active low |

The repository's wiring guide specifies a common ground, cautions that ESP32 GPIO is 3.3 V logic, and says not to drive the buzzer directly from a GPIO pin. See [the wiring and electrical-safety guide](./ARCHITECTURE_AND_WIRING.md).

### 5.2 Rates and transformations on the ESP32

| Signal or action | Firmware rate | Processing before it reaches ROS 2 |
|---|---:|---|
| MAX6675 conversion/read | 4 Hz (one read every 250 ms) | Checks bus/error bits; extracts a 12-bit temperature count; converts count × 0.25 to °C |
| MPU6050 sample | 50 Hz (one sample every 20 ms) | Converts accelerometer counts to `g`, gyroscope counts to degrees/second, subtracts a low-pass gravity estimate |
| JSONL telemetry | 10 Hz (one line every 100 ms) | Sends most recent valid temperature plus vibration-window summaries and health flags |
| ESP32 command heartbeat | 1 Hz from the bridge | Keeps ROS-controlled indicators active and communicates actuator state |
| ESP32 communication failsafe | After 3 seconds without a valid command | Returns to local temperature thresholds and indicates lost ROS communication |

Since the thermocouple is sampled at 4 Hz but telemetry is sent at 10 Hz, several consecutive telemetry packets can contain the most recently sampled temperature. The bridge publishes the valid temperature value in each valid telemetry packet; those repeats are then processed by the ROS temperature monitor.

### 5.3 Temperature conversion

The firmware reads the MAX6675 output word and rejects invalid conditions such as an absent module, a zero bus value, an open thermocouple, or an out-of-range temperature. For a valid word, the firmware extracts the temperature count and computes:

```text
temperature_C = extracted_count × 0.25 °C
```

Thus, the ROS field named `raw_temp_c` means the **unfiltered Celsius measurement**. It is not the original SPI bit word or thermocouple voltage. This distinction matters when comparing “raw” values in the dashboard with electrical sensor data.

### 5.4 Vibration conversion

The MPU6050 provides accelerometer and gyroscope counts. Firmware converts the accelerometer to `g` using the configured ±2 g sensitivity and gyroscope readings to degrees per second using the configured ±250 dps sensitivity. For each sample:

```text
dynamic_axis = measured_acceleration_axis - slow_gravity_baseline_axis
dynamic_magnitude = sqrt(dynamic_x² + dynamic_y² + dynamic_z²)
gyro_magnitude = sqrt(gx² + gy² + gz²)

vibration_RMS_g = sqrt(sum(dynamic_magnitude²) / sample_count)
vibration_peak_g = max(dynamic_magnitude)
gyro_RMS_dps = sqrt(sum(gyro_magnitude²) / sample_count)
```

The slow baseline is updated using an EMA-like low-pass calculation with coefficient 0.04. Subtracting it helps remove the static gravity vector and makes the dynamic vibration magnitude less dependent on sensor tilt. Firmware clears the accumulated sums after each telemetry frame.

### 5.5 Example raw JSONL packet

The following is the **protocol example in the repository documentation**, not a claim that these exact values came from the attached hardware:

```json
{
  "type": "telemetry",
  "seq": 101,
  "ts_ms": 10100,
  "temp_c": 28.50,
  "tc_ok": true,
  "tc_err": "",
  "mpu_ok": true,
  "ax_g": 0.012,
  "ay_g": -0.005,
  "az_g": 0.998,
  "vib_rms_g": 0.014,
  "vib_peak_g": 0.031,
  "gyro_rms_dps": 0.74,
  "btn_reset": false,
  "comm_ok": true
}
```

| Field | Meaning |
|---|---|
| `type` | Frame type; the bridge accepts sensor frames whose type is `telemetry`. |
| `seq` | Increasing packet sequence number from the firmware. |
| `ts_ms` | ESP32 millisecond counter; it is not a UTC timestamp. |
| `temp_c` | Latest valid temperature in °C. |
| `tc_ok`, `tc_err` | Thermocouple validity flag and explanatory error text. |
| `mpu_ok` | Whether the MPU6050 is considered operational. |
| `ax_g`, `ay_g`, `az_g` | Latest acceleration axes in units of gravitational acceleration (`g`). |
| `vib_rms_g`, `vib_peak_g` | Dynamic acceleration RMS and peak for the firmware's recent window. |
| `gyro_rms_dps` | Gyroscope angular-speed RMS in degrees per second. |
| `btn_reset` | Debounced hardware reset-button event. |
| `comm_ok` | ESP32's view of whether it has recently received a valid command from ROS 2. |

The serial bridge validates JSON structure, types, finite numeric values, and basic temperature/vibration ranges before publishing sensor topics. It does not publish temperature when `tc_ok` is false; withholding readings lets the temperature watchdog eventually mark the stream `STALE`.

## 6. ROS 2 processing and signal preprocessing

### 6.1 Temperature EMA

The temperature monitor subscribes to `/machine/temperature`. Let:

- `x[k]` = current unfiltered temperature reading at sample `k`;
- `y[k]` = filtered temperature at sample `k`;
- `α` (alpha) = smoothing coefficient, default 0.2.

The filter is:

```text
y[k] = α × x[k] + (1 − α) × y[k−1]
```

For the first received value, the filter is initialized directly: `y[0] = x[0]`.

With `α = 0.2`, 20% of the new measurement and 80% of the previous filtered value contribute to the next output. Lower alpha smooths short-term changes more strongly but adds lag; alpha 1.0 makes the filtered value equal the current raw sample. The hardware and simulation configurations use alpha 0.2; deterministic test configuration can use 1.0.

### 6.2 Temperature thresholds, hysteresis, and stale state

| Condition on filtered temperature | Effect on alarm latch |
|---|---|
| `temperature >= 80.0 °C` | Set alarm active |
| `75.0 °C <= temperature < 80.0 °C` | Keep the prior alarm state; this is the hysteresis band |
| `temperature < 75.0 °C` | Clear alarm active |

The two thresholds stop the alarm from rapidly switching on and off near one boundary. The machine state is `ALARM` when the alarm latch is set and `NORMAL` otherwise. If no temperature arrives for more than 1.0 second, the state changes to `STALE`. The safe `/machine/reset` service is rejected if the stream is stale, if no valid reading has arrived, or if filtered temperature is not strictly below 75 °C.

> The threshold state and ML health class are related but not identical. A temperature between 75 °C and 80 °C may leave the hysteresis alarm in `NORMAL`, while the ML health rule labels it `WARNING`.

### 6.3 Vibration statistics and alert state

The vibration monitor consumes `/machine/vibration_features` and keeps up to 20 feature messages by default (about 2 seconds when updates arrive at 10 Hz). It reports a rolling mean and standard deviation of the incoming RMS values, the largest peak in the window, a crest-factor ratio, and gyroscope RMS.

| Statistic | Meaning in this implementation |
|---|---|
| RMS (`g`) | Root-mean-square dynamic vibration for a firmware reporting window |
| Peak (`g`) | Maximum dynamic acceleration magnitude for a reporting window |
| Rolling mean (`g`) | Mean of recent firmware RMS values |
| Rolling standard deviation (`g`) | Population standard deviation of recent RMS values |
| Crest factor | Largest rolling peak divided by mean RMS; zero when mean RMS is near zero |
| Gyro RMS (`dps`) | Reported angular-speed RMS summary |

Classification uses the current RMS and the larger of the current/rolling peak:

| Rule | Vibration status |
|---|---|
| RMS ≥ 0.35 g **or** peak ≥ 0.75 g | `CRITICAL` |
| Else, RMS ≥ 0.15 g | `WARNING` |
| Otherwise | `NORMAL` |
| No features for more than 1.5 seconds | `STALE` |

The rolling statistics are descriptive summaries, not a spectral analysis. The implementation does not compute frequency-domain features such as an FFT spectrum.

### 6.4 Temperature/vibration processing diagram

```mermaid
flowchart TD
    T0["Unfiltered temperature x[k]"] --> EMA["EMA: y[k] = αx[k] + (1-α)y[k-1]"]
    EMA --> TH["80 °C high / 75 °C low hysteresis"]
    EMA --> ST["1.0 s no-reading watchdog"]
    TH --> S["NORMAL or ALARM"]
    ST --> S2["STALE"]

    AX["50 Hz MPU6050 acceleration"] --> G["Estimate slow gravity baseline"]
    G --> SUB["Subtract baseline from x/y/z"]
    SUB --> MAG["Dynamic magnitude"]
    MAG --> AGG["RMS + peak per telemetry window"]
    AGG --> ROLL["20-message rolling statistics"]
    ROLL --> VC["NORMAL / WARNING / CRITICAL / STALE"]
```

## 7. Machine-learning pipeline

### 7.1 What “machine learning” means in this project

The ML component contains two separate estimators:

1. **Isolation Forest** — an unsupervised anomaly detector. It learns the geometry of the feature space and flags points that are easier to isolate from the learned population.
2. **Random Forest Regressor** — a supervised regression model. It learns relationships between historical features (`X`) and future temperature targets (`Y`).

There is **not** a trained classifier that directly learns `NORMAL`, `WARNING`, `CRITICAL`, and `ANOMALOUS`. Those application labels are assigned by deterministic rules in the prediction node using thresholds, vibration status, anomaly output, and the +1 minute forecast.

### 7.2 Training data

The training feature builder expects elapsed time, temperature, and vibration columns. Peak vibration and gyroscope RMS are also used when available. `is_abnormal` is optional and is not one of the model's sensor feature columns.

| Dataset source | Temperature/vibration content | Label/provenance handling |
|---|---|---|
| Synthetic baseline generator | Simulated temperature trajectory and vibration, ordinarily one row per second | `data_source` is `SYNTHETIC_SIMULATED_NOT_REAL`; generated rows are not real machine evidence |
| ROS 2 real-data collector | Writes a synchronized row every 1 second, with filtered temperature in `temp_c`, unfiltered temperature in `raw_temp_c`, vibration values, status, and operator label | Stamps `REAL_MACHINE_RECORDING`; computes `is_abnormal` from active alarm or selected fault labels |
| Adaptive stream buffer | Stores readings from the running ROS 2 prediction node in SQLite | Identifies trained models as `ADAPTIVE_ROS2_STREAM`; training is retriggered in batches |

The CSV collector's `operating_label` defaults to `NORMAL`. Operators must set meaningful labels for fault runs; a wrong label can make the derived `is_abnormal` value misleading. See [data_collector_node.py](../machine_temperature_monitor/data_collector_node.py), [generate_synthetic_data.py](../ml/generate_synthetic_data.py), and [adaptive_trainer.py](../machine_temperature_monitor/adaptive_trainer.py).

### 7.3 Feature preparation before training

Training sorts input rows by `elapsed_sec`, then calculates rolling features. It does **not** resample irregular timestamps to a fixed rate. Consequently, row shifts such as “60 rows” represent one minute only when the data really is sampled once per second.

| Derived feature family | Preparation |
|---|---|
| 10-row mean | Arithmetic mean of the current value and up to nine preceding rows |
| 10-row RMS | `sqrt(mean(value²))` over the 10-row window |
| 10-/30-row standard deviation | Pandas rolling sample standard deviation; initial undefined values are filled with zero |
| Temperature lag | Temperature shifted backward by 10, 30, or 60 rows; initial missing lag values are backfilled |
| Temperature slope | `(current_temp - lagged_temp) / 10` or `/ 30`; intended to describe change over the row interval |
| 30-row temperature mean/std | Rolling temperature statistics over the recent 30 rows |
| Forecast targets | Temperature shifted forward by 60, 180, and 300 rows |

At a regular 1 Hz sampling rate, 10, 30, and 60 rows correspond approximately to 10 seconds, 30 seconds, and 60 seconds. Five minutes is 300 rows. Since the trainer does not resample or derive shifts from timestamps, this interpretation is only valid for a regular one-row-per-second dataset.

### 7.4 `X`: model input variables

`X` means the matrix of explanatory/input features provided to a model. Each row of `X` describes the current operating context using sensor readings and engineered historical values.

#### Isolation Forest input vector — 11 features

| Order | `X` feature | Meaning |
|---:|---|---|
| 1 | `temp_c` | Current temperature value used by the ML stream |
| 2 | `temp_avg_10` | Mean temperature over the 10-reading window |
| 3 | `temp_rms_10` | RMS temperature over that window |
| 4 | `dT_dt_10s` | Temperature change relative to the 10-row lag, divided by 10 |
| 5 | `temp_std_30s` | Temperature standard deviation over the 30-row window |
| 6 | `vib_rms_g` | Current firmware vibration RMS |
| 7 | `vib_avg_10` | Mean of the recent 10 vibration RMS values |
| 8 | `vib_rms_10` | RMS of the recent 10 vibration RMS values |
| 9 | `vib_peak_g` | Current firmware vibration peak |
| 10 | `vib_std_10s` | Standard deviation of recent vibration RMS values |
| 11 | `gyro_rms_dps` | Gyroscope angular-speed RMS |

#### Random Forest temperature input vector — 13 features

| Order | `X` feature | Meaning |
|---:|---|---|
| 1 | `temp_c` | Current temperature value |
| 2 | `temp_avg_10` | Mean temperature over the recent 10 readings |
| 3 | `temp_rms_10` | RMS temperature over the recent 10 readings |
| 4 | `temp_std_10` | Standard deviation of temperature over the recent 10 readings |
| 5 | `temp_lag_10s` | Temperature 10 rows earlier |
| 6 | `temp_lag_30s` | Temperature 30 rows earlier |
| 7 | `temp_lag_60s` | Temperature 60 rows earlier |
| 8 | `dT_dt_10s` | Change from the 10-row lag divided by 10 |
| 9 | `dT_dt_30s` | Change from the 30-row lag divided by 30 |
| 10 | `temp_mean_30s` | Mean temperature over the recent 30 rows |
| 11 | `temp_std_30s` | Temperature standard deviation over the recent 30 rows |
| 12 | `vib_rms_10` | RMS of recent vibration RMS values |
| 13 | `vib_avg_10` | Mean of recent vibration RMS values |

Feature order is significant: the live prediction node must construct each vector in the same order used by training. Training and inference code currently define matching feature lists.

### 7.5 `Y`: model output variables and learning targets

For supervised forecasting, `Y` is a three-column target matrix. Each row contains temperatures observed later than the corresponding `X` row.

| `Y` column | Training target | Intended horizon at 1 Hz |
|---|---|---|
| `target_1m` | Temperature 60 rows after the current feature row | +1 minute |
| `target_3m` | Temperature 180 rows after the current feature row | +3 minutes |
| `target_5m` | Temperature 300 rows after the current feature row | +5 minutes |

Rows missing any of the three target temperatures are removed for the multi-output regressor. The returned values are point forecasts in °C, not confidence intervals and not guarantees.

> There are two common uses of the letter `y` in this codebase. In EMA equations, `y[k]` is the filtered temperature at a time step. In ML notation, uppercase `Y` is the future-temperature target matrix. These are different concepts.

### 7.6 Models and configured hyperparameters

| Model | Algorithm and configuration | What it learns/returns |
|---|---|---|
| Anomaly detector | `StandardScaler` + `IsolationForest(n_estimators=150, contamination=0.015, random_state=42)` | An anomaly decision and continuous decision score from 11 features |
| Temperature predictor | `StandardScaler` + `RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1)` | Three temperatures: +1, +3, and +5 minutes |

`StandardScaler` centers features around their training means and scales them by standard deviation. An Isolation Forest isolates unusual points by random feature splits; its `contamination` setting configures an expected outlier fraction for the training population. A Random Forest averages predictions from many decision trees. `max_depth` limits tree depth, `min_samples_leaf` requires a minimum number of examples at a leaf, `random_state` makes random choices repeatable, and `n_jobs=-1` permits use of available CPU cores.

When `is_abnormal` is present, the Isolation Forest is fit using labelled normal rows if at least 50 normal samples are available; otherwise it is fit on all rows. The labels do not turn it into a supervised fault classifier. When possible, labels are also used to compute evaluation metrics.

The trainer uses a chronological 80/20 train/test split for forecasting, avoiding a random shuffle of time-series rows. It runs five-fold `TimeSeriesSplit` cross-validation only when at least 120 usable rows are available; the reported CV metric is for the 1-minute horizon. The trainer calculates error/fit statistics such as MAE, RMSE, R², MAPE-derived score, and the percentage of predictions within 1 °C / 2 °C. These metrics do not by themselves establish performance on a real machine.

### 7.7 Live inference and anomaly debounce

At runtime, the prediction node subscribes to `/machine/filtered_temperature` (not the raw-temperature topic) and to vibration summaries. It retains recent values, periodically constructs features, and publishes:

- `/machine/anomaly`: JSON including `is_anomaly`, `anomaly_score`, `health_class`, model status/provenance, and forecast values;
- `/machine/predicted_temperature`: an array ordered as +1 minute, +3 minutes, +5 minutes.

The Isolation Forest's continuous decision score is **not a probability**. If an ML model is unavailable, the node can use heuristic fallback rules. A model/fallback anomaly must persist for three inference samples before the public `is_anomaly` state is set, reducing single-sample flicker.

The node's adaptive retraining records one row on each eligible prediction-timer cycle (default 1 Hz), using the latest filtered temperature, vibration summary, status, and a health-derived abnormal flag. Batch retraining is triggered after the configured 500 pending readings and minimum history requirements; the default hardware configuration bounds a training window to 3,600 rows. The adaptive trainer supplies elapsed-time values, atomically saves new models, and then replaces the in-memory model. It is not a continuously updated/online Random Forest.

### 7.8 Health class rules

The health class is calculated in the prediction node in priority order:

| Priority | Rule | Health class |
|---:|---|---|
| 1 | Temperature status `ALARM` or `STALE`; critical vibration; or temperature at/above 80 °C | `CRITICAL` |
| 2 | Debounced anomaly flag is true | `ANOMALOUS` |
| 3 | Temperature at/above 75 °C; +1 minute forecast at/above 80 °C; or warning vibration | `WARNING` |
| 4 | None of the above | `NORMAL` |

If temperature input is unavailable/stale, forecast outputs are published as unavailable rather than presenting a normal-looking value.

### 7.9 ML workflow diagram

```mermaid
flowchart TD
    SOURCE["Synthetic CSV or real/adaptive recordings"] --> RAWCOL["Required sensor columns + elapsed time"]
    RAWCOL --> SORT["Sort rows by elapsed_sec"]
    SORT --> FE["Rolling means/RMS/std, lags, slopes"]
    FE --> XM["11-column X for Isolation Forest"]
    FE --> XR["13-column X for Random Forest"]
    FE --> Y["Y = temperature at +60/+180/+300 rows"]
    XM --> IF["Scaler + IsolationForest"]
    XR --> SPLIT["Chronological train/test split"]
    Y --> SPLIT
    SPLIT --> RF["Scaler + multi-output RandomForestRegressor"]
    IF --> LIVE["ROS 2 live inference"]
    RF --> LIVE
    LIVE --> OUT["Anomaly score/flag + 1/3/5 min forecasts"]
    OUT --> HC["Rule-based health class"]
    HC --> ACT["Dashboard + actuator controller"]
```

## 8. Example: original reading versus processed values

### 8.1 Captured local runtime example

The workspace has an **ignored, local** SQLite telemetry database (`data/machine_telemetry.db`) that is not part of the Git repository. The following example is a row from that local runtime snapshot, not an included training CSV and not a controlled benchmark. Its corresponding communication-state record reported the serial connection open and the thermocouple and MPU6050 healthy.

| Stage / variable | Captured value | Units | Explanation |
|---|---:|---|---|
| Database capture time | `2026-12-02 20:41:57.506820 UTC` | timestamp | Time of the stored dashboard telemetry row |
| Original ROS temperature (`raw_temp_c`) | `67.000` | °C | Unfiltered temperature supplied to the ROS temperature pipeline |
| Processed temperature (`filtered_temp_c`) | `67.105986` | °C | EMA-filtered temperature recorded at the bridge persistence tick |
| Temperature status | `NORMAL` | label | Deterministic threshold state at capture |
| Alarm active | `0` / false | Boolean | No threshold alarm was active |
| Vibration RMS | `0.0243` | g | Firmware-window dynamic vibration RMS |
| Vibration peak | `0.0515` | g | Firmware-window dynamic vibration peak |
| Gyroscope RMS | `0.726` | degrees/second | Reported gyro magnitude RMS |
| Anomaly flag | `0` / false | Boolean | Model did not mark this row anomalous |
| Anomaly score | `0.2736` | score, not probability | Isolation Forest decision score reported at this capture |
| Health class | `NORMAL` | label | Combined rule-based class |
| Forecast outputs | `66.05 / 67.96 / 67.38` | °C at +1 / +3 / +5 min | Point forecasts captured from the running node |
| Model source | `ADAPTIVE_ROS2_STREAM` | provenance label | Runtime metadata reported adaptive-stream training |

The displayed raw and filtered values are cached and persisted from separate ROS topics; the bridge writes snapshots at 2 Hz, while the temperature source can publish at 10 Hz. Therefore, a database row is a useful near-time comparison, but it does not preserve every raw sample or guarantee that the two cached topic values represent the identical sensor instant.

### 8.2 What happens to that reading

The temperature monitor's exact update is `filtered[k] = 0.2 × raw[k] + 0.8 × filtered[k−1]`. The telemetry database does not store every 10 Hz EMA step, so the exact immediately preceding filter state for the selected 2 Hz snapshot is not available in that row. It would be misleading to substitute the previous database row as `filtered[k−1]` and claim an exact equation check.

The practical transformation chain is:

| Order | Value | Example or rule |
|---:|---|---|
| 1 | Sensor conversion | MAX6675 digital count × 0.25 °C |
| 2 | Raw temperature | `67.000 °C` in the selected runtime row |
| 3 | EMA update | Mix current raw reading with the immediately previous 10 Hz filtered value using α = 0.2 |
| 4 | Stored filtered temperature | `67.105986 °C` in the selected runtime row |
| 5 | Safety state | Compare filtered value with 80 °C / 75 °C thresholds; stale watchdog also applies |
| 6 | ML feature vector | Combine current temperature, rolling window statistics, lags/slopes, and vibration features |
| 7 | Application outputs | Anomaly result, health class, forecast points, alarm and actuator state |

### 8.3 Captured 10-reading ML preprocessing values

The same local runtime database's `ml_extra_json` field contained a recent ML-node diagnostic snapshot reporting 10 temperature readings and 10 vibration readings. It is an ML-window illustration; it is **not** the exact same instant as the dashboard row above.

| Processed ML field | Captured value | Units | How to read it |
|---|---:|---|---|
| `actual_temp_c` | `67.28` | °C | Current temperature used/reported by the ML node |
| `temp_avg_10_c` | `67.333` | °C | Mean across the recent 10-temperature window |
| `temp_rms_10_c` | `67.333` | °C | RMS across those temperature values |
| `vib_rms_g` | `0.0258` | g | Latest reported vibration RMS |
| `vib_avg_10_g` | `0.03813` | g | Mean of the recent 10 vibration RMS values |
| `vib_rms_10_g` | `0.0387` | g | RMS of the recent 10 vibration RMS values |
| `window_10_temp_count` | `10` | samples | Number of temperature points in the ML window |
| `window_10_vib_count` | `10` | samples | Number of vibration points in the ML window |

RMS is `sqrt(mean(value²))`. For temperature, all values are positive and in a narrow range, so RMS is numerically close to the mean; it is not the same quantity as temperature variance. The same calculation applied to vibration values summarizes their magnitudes.

### 8.4 Example raw-to-derived vibration values from the protocol

The protocol's example packet has `vib_rms_g = 0.014`, `vib_peak_g = 0.031`, and `gyro_rms_dps = 0.74`. Under configured thresholds, this single current feature reading is below the warning RMS threshold (0.15 g), the critical RMS threshold (0.35 g), and the peak limit (0.75 g). The vibration status is therefore `NORMAL`, provided the stream is not stale.

## 9. Outputs and how they control the machine

### 9.1 Distinct outputs

| Output | Producer | Purpose |
|---|---|---|
| `/machine/filtered_temperature` | Temperature monitor | Smoothed temperature for display and ML |
| `/machine/status` | Temperature monitor | Deterministic `NORMAL`, `ALARM`, or `STALE` |
| `/machine/alarm` | Temperature monitor | Boolean threshold alarm latch |
| `/machine/vibration_summary` | Vibration monitor | JSON vibration statistics and status |
| `/machine/vibration_alert` | Vibration monitor | Boolean alert for warning/critical vibration |
| `/machine/anomaly` | ML prediction node | Anomaly score/flag, health class, forecast metadata |
| `/machine/predicted_temperature` | ML prediction node | Three point forecasts ordered +1/+3/+5 minutes |
| `/machine/fan_status` | Actuator controller | Boolean logical cooling/fan state |
| `/esp32/cmd_json` | Actuator controller | JSON command forwarded to the ESP32 |
| `/diagnostics`, `/machine/sensor_health` | Monitor/bridge nodes | Sensor, link, and machine diagnostic state |

### 9.2 Actuator decision priority

The actuator controller combines alarm, temperature status, ML health class, and vibration alert:

1. `ALARM` / `CRITICAL` → red LED, buzzer, fan on.
2. `STALE` → red and yellow LEDs, fan on, buzzer optional (default off).
3. `WARNING`, `ANOMALOUS`, or vibration alert → yellow LED, fan on, buzzer off.
4. `NORMAL` → green LED only, fan off, buzzer off.

It publishes fan state to ROS 2 and sends a JSON command to the bridge. The bridge serializes that command to the ESP32. If communication is lost for more than three seconds, the ESP32 firmware independently falls back to local temperature thresholds and a link-loss indication.

```mermaid
flowchart LR
    TEMP["Temperature alarm/status"] --> DECIDE["Actuator priority rules"]
    VIB["Vibration alert"] --> DECIDE
    ML["ML health class"] --> DECIDE
    DECIDE --> ROS["/machine/fan_status"]
    DECIDE --> CMD["/esp32/cmd_json"]
    CMD --> BR["Serial bridge"]
    BR --> MCU["ESP32"]
    MCU --> OUTPUT["LEDs + buzzer + local failsafe"]
```

## 10. ROS 2 communication and persistence

ROS 2 nodes exchange messages via topics. A topic has a message type and a Quality of Service (QoS) policy. Sensor topics use best-effort delivery to avoid blocking on old measurements; state/alarm topics use reliable delivery, and important state topics use transient-local durability so a late-joining subscriber can receive the latest published state. See [DDS_AND_QOS.md](./DDS_AND_QOS.md) and [qos_profiles.py](../machine_temperature_monitor/qos_profiles.py).

| Topic | Main message type | Typical contents |
|---|---|---|
| `/machine/temperature` | `sensor_msgs/Temperature` | Unfiltered temperature |
| `/machine/filtered_temperature` | `sensor_msgs/Temperature` | EMA-filtered temperature |
| `/machine/vibration` | `sensor_msgs/Imu` | Acceleration and angular velocity |
| `/machine/vibration_features` | `std_msgs/Float32MultiArray` | RMS g, peak g, gyro RMS dps in that order |
| `/machine/status` | `std_msgs/String` | `NORMAL`, `ALARM`, or `STALE` |
| `/machine/alarm` | `std_msgs/Bool` | Threshold alarm active or not |
| `/machine/anomaly` | `std_msgs/String` | JSON ML anomaly/health/forecast detail |
| `/machine/predicted_temperature` | `std_msgs/Float32MultiArray` | +1, +3, +5 minute predictions |
| `/machine/vibration_summary` | `std_msgs/String` | JSON rolling vibration statistics |
| `/machine/sensor_health` | `diagnostic_msgs/DiagnosticArray` | Serial, thermocouple, and IMU health |

### Dashboard storage path

The dashboard bridge subscribes to ROS 2 state and stores:

- `live_state`: the latest combined state, one row;
- `telemetry`: append-only time-series history, bounded by configured retention;
- `events`: status, health, communication and sensor events;
- `comms_state`: latest serial/sensor diagnostics;
- `ui_commands`: commands queued by the dashboard and their outcomes.

SQLite Write-Ahead Logging (WAL) lets the ROS bridge write while the dashboard reads. The dashboard opens the DB read-only to show live status, plots, ML output, alarm events, analytics, and communication health. UI actions are inserted into `ui_commands`; the bridge polls this table and calls ROS services. The dashboard does not invent hardcoded example readings.

```mermaid
sequenceDiagram
    participant ROS as ROS 2 nodes
    participant DBB as dashboard_bridge
    participant DB as SQLite WAL
    participant UI as Streamlit dashboard
    UI->>DB: Read live_state / telemetry / events
    ROS->>DBB: Publish sensor, alarm, ML, and health topics
    DBB->>DB: Persist current state and history
    UI->>DB: Insert UI command as PENDING
    DBB->>DB: Poll command queue
    DBB->>ROS: Call reset or simulation service
    DBB->>DB: Store command result
    UI->>DB: Display result
```

## 11. Collection, evidence, and test workflow

### 11.1 ML data collection

`ml_data_collector` samples the live stream every second and writes timestamp, elapsed seconds, filtered and raw temperature, vibration features, machine status, alarm state, operator label, abnormal flag, and data provenance to a CSV in `ml/datasets/`.

The synthetic data generator creates a labelled baseline with `data_source = SYNTHETIC_SIMULATED_NOT_REAL`. A real-data collector writes `data_source = REAL_MACHINE_RECORDING`. These provenance strings should be preserved when creating or retraining models; do not present simulated rows as real machine measurements.

### 11.2 Evidence logger

`evidence_logger` samples at 10 Hz and writes a timestamped CSV with raw temperature, filtered temperature, alarm state, status, and event. It can render a plot with raw/filtered temperature, thresholds, alarm timeline, status, and reset markers. This evidence logger and ML dataset collector serve different purposes and use different sampling rates/schemas.

### 11.3 Model artifacts and reproducibility

The training process writes `anomaly_model.joblib`, `temp_predictor.joblib`, and `model_metadata.json` under `ml/models/`. The `.gitignore` excludes generated CSV datasets, model joblib files, model JSON metadata, and SQLite DB files. The repository file listing contains the source code but not a committed trained model or generated CSV dataset. Therefore:

- a clean checkout may not have a trained model ready to load;
- the prediction node may use its documented heuristic fallback until training artifacts are created;
- the locally observed adaptive model and telemetry snapshot are not reproducible from Git alone;
- predictions trained on the synthetic baseline must be treated as demonstration values until validated/retrained with representative real-machine runs.

The project ML documentation itself cautions that simplified synthetic dynamics do not capture real spindle/pump thermal time constants, load schedules, or vibration spectra, and that temperature-only sensing cannot reliably diagnose mechanical failure.

### 11.4 Suggested end-to-end sequence

```mermaid
flowchart TD
    SETUP["Install ROS 2 + Python dependencies"] --> BUILD["Build the ROS 2 package"]
    BUILD --> MODE{"Choose input mode"}
    MODE -->|"Simulation"| SIM["Launch simulation_system"]
    MODE -->|"ESP32"| HW["Flash firmware; connect sensors; launch hardware_system"]
    SIM --> TOPICS["Check temperature/vibration/status topics"]
    HW --> TOPICS
    TOPICS --> BASE{"Have a trained model?"}
    BASE -->|"No"| SYN["Generate synthetic data and train baseline"]
    BASE -->|"Yes"| RUN["Run prediction node"]
    SYN --> RUN
    RUN --> DASH["Observe dashboard and alarms"]
    DASH --> COLLECT["Collect representative labelled runs"]
    COLLECT --> TRAIN["Train/retrain on real recorded data"]
    TRAIN --> VALIDATE["Evaluate on time-separated data and verify safely"]
```

Useful repository commands are documented in [README.md](../README.md) and [ml/README.md](../ml/README.md). The normal launch options include simulation mode and hardware mode with a configurable serial port. The package's ROS 2 executables are registered in [setup.py](../setup.py).

## 12. Worked variable example: `X` versus `Y`

Suppose a training row has current temperature and vibration readings plus recent history. The feature builder turns those into one row of `X`. It also looks ahead in the time series to fill `Y`.

| Symbol | Role | Example shape | Example meaning |
|---|---|---|---|
| `x[k]` | EMA input | One scalar | Raw temperature at sample `k` |
| `y[k]` | EMA output | One scalar | Filtered temperature at sample `k` |
| `X_anomaly[k]` | Isolation Forest input | 11 numbers | Temperature/vibration context for anomaly detection |
| `X_forecast[k]` | Regressor input | 13 numbers | Temperature/vibration history for forecasting |
| `Y[k]` | Forecast training output | 3 numbers | Temperature at +1, +3 and +5 minutes (row horizons) |
| `is_abnormal[k]` | Optional label/selection metadata | 0 or 1 | Used to select normal training rows and/or evaluate anomaly detection; not a fourth forecast target |
| `is_anomaly` | Live model/application output | Boolean | Debounced anomaly decision |
| `health_class` | Rule-based application output | Category | `NORMAL`, `WARNING`, `CRITICAL`, or `ANOMALOUS` |

The input matrix `X` describes what the machine was doing at the current time. The target matrix `Y` describes what temperature was observed later. Training compares the regressor's prediction of `Y` with the actual future values and adjusts the learned trees; inference has no future measurement yet, so it only returns the forecast.

## 13. Glossary: terms used in this report and code

| Term | Plain-language explanation |
|---|---|
| **Accelerometer** | Sensor that measures acceleration along three axes. |
| **Adaptive retraining** | Refit model artifacts from a stored batch of recent readings after a configured threshold; not per-sample online learning. |
| **Alarm latch** | A stored Boolean state that remains active after the high threshold is crossed until the clear condition is met. |
| **Anomaly** | A data point or pattern that differs from the learned normal population; not automatically a confirmed mechanical fault. |
| **Anomaly score** | A numeric Isolation Forest decision value. In this implementation it is not a probability. |
| **Backfill** | Filling missing early lag values using later available values; the trainer uses it for the initial lag rows. |
| **Celsius (°C)** | Temperature unit used in sensor messages, thresholds, and forecast outputs. |
| **Contamination** | Isolation Forest configuration for the expected proportion of outliers in the training population. |
| **Crest factor** | Ratio between peak magnitude and RMS magnitude; high peaks relative to average energy can raise this ratio. |
| **CSV** | Comma-separated text format used to store collected or generated tabular data. |
| **DDS** | Data Distribution Service, the middleware used by ROS 2 to exchange messages. |
| **Decision tree** | A model that applies a sequence of feature-based splits to reach an output. |
| **Durability (QoS)** | Whether a late subscriber can receive a previously published state. Transient-local retains recent state for connected publishers. |
| **EMA** | Exponential Moving Average; a low-cost filter that weights recent values and gradually discounts older ones. |
| **Feature** | A numeric input column derived from sensor readings or their history. |
| **GPIO** | General-purpose input/output pin on the ESP32. |
| **Gyroscope** | Sensor that measures angular velocity around three axes. |
| **Hysteresis** | Using different thresholds to activate and clear an alarm, preventing rapid switching near one boundary. |
| **I²C** | Two-wire serial bus used by the MPU6050 in this project. |
| **Isolation Forest** | Tree-based unsupervised algorithm that identifies points that are unusually easy to separate from other points. |
| **JSONL / JSON Lines** | Text protocol where every line is a separate JSON object. |
| **K-type thermocouple** | Temperature sensor made from two different metal conductors; the MAX6675 converts its signal to a digital temperature reading. |
| **Lag** | A historical value from a fixed number of rows before the current row. |
| **MAE** | Mean Absolute Error: average absolute difference between predicted and observed values. Lower is better in the same unit. |
| **MAPE** | Mean Absolute Percentage Error: average relative prediction error, expressed as a percentage; can be unstable when actual values approach zero. |
| **MPU6050** | Six-axis device containing a three-axis accelerometer and a three-axis gyroscope. |
| **Multi-output regression** | One regression estimator that returns multiple numeric targets, here three future temperatures. |
| **`n_estimators`** | Number of trees used by the forest model. |
| **`n_jobs=-1`** | Ask the estimator to use all available CPU workers for supported operations. |
| **Peak** | Largest observed magnitude in a measurement window. |
| **Precision / recall / F1** | Classification evaluation measures: precision describes correctness among predicted positives; recall describes recovered true positives; F1 combines both. |
| **QoS** | ROS 2 Quality of Service settings that control message reliability, history, durability, and related delivery behavior. |
| **Random Forest** | Ensemble of decision trees whose predictions are combined to reduce reliance on one tree. |
| **R²** | Coefficient of determination, a measure comparing prediction error to a baseline based on the mean; it can be negative on poor predictions. |
| **Regression** | Predicting a numeric value, such as temperature, rather than a category. |
| **Reliable / best effort** | Reliable QoS tries to deliver messages; best effort prioritizes timely sensor updates and may drop samples. |
| **RMS** | Root Mean Square: square values, average them, then take the square root; a magnitude/energy-style summary. |
| **RMSE** | Root Mean Squared Error: square-root of the average squared prediction error; larger errors receive more weight than in MAE. |
| **Rolling window** | A fixed number of recent rows used to calculate statistics. |
| **Scaler / StandardScaler** | Transforms each feature using the training mean and standard deviation. |
| **SPI** | Serial Peripheral Interface; the MAX6675 communication interface described in this project's wiring. |
| **Stale data** | Data that has not arrived within the configured timeout; it signals loss of trustworthy current readings. |
| **Supervised learning** | Learning from input rows paired with known output targets. The temperature forecaster is supervised. |
| **Synthetic data** | Computer-generated example values; useful for pipeline testing but not proof of real machine behavior. |
| **Target** | The known desired output used to train a supervised model; here, future temperature. |
| **TimeSeriesSplit** | Cross-validation that preserves temporal order, training on earlier observations and validating on later observations. |
| **Transient-local** | ROS 2 QoS durability setting allowing a late subscriber to receive the publisher's retained recent sample. |
| **Unsupervised learning** | Finding patterns without a target label for every training row; the Isolation Forest is primarily unsupervised. |
| **WAL** | SQLite Write-Ahead Logging mode, allowing readers and a writer to work concurrently more effectively. |
| **`X`** | In ML notation, the matrix of input features. |
| **`Y`** | In ML notation, the matrix of target outputs. |
| **`g`** | Acceleration unit relative to standard Earth gravity (approximately 9.80665 m/s²). |
| **dps** | Degrees per second, a unit of angular velocity. |

## 14. Interpretation and limitations

1. **Threshold logic is more deterministic than the ML estimate.** The 80 °C alarm, 75 °C clear threshold, stale timeout, and vibration cutoffs are explicit rules. Forecasts and anomaly scores are data-dependent estimates.
2. **Synthetic training is not machine validation.** Synthetic data supports demonstration and pipeline checks only. Real equipment has complex thermal and mechanical behavior.
3. **A model output is not a diagnosis.** An anomaly may indicate a new operating regime, sensor disturbance, or actual fault. It should prompt investigation, not be treated as a definitive cause.
4. **Sampling assumptions matter.** Training lags and prediction horizons are row-count-based. If rows are not at the expected regular interval, 60 rows do not necessarily mean 60 seconds.
5. **Live/training windows may differ.** Training's rolling windows operate on one-second collector rows. Live sensor callbacks may arrive around 10 Hz, while inference itself runs at 1 Hz. The live 10-reading rolling window can therefore represent a different duration from the training 10-row window. The separate inference-time lag history also depends on its timer. This is a potential feature-distribution mismatch to evaluate before relying on forecasts.
6. **Initial lag rows are backfilled.** Initial examples may contain values filled from later rows, so they do not represent a strictly past-only history. The effect should be considered when interpreting early training samples.
7. **No committed benchmark or pre-trained artifact was found.** A model metric should not be quoted as a real-machine accuracy claim unless it is produced from a documented dataset and an appropriate time-separated evaluation.
8. **Sensor calibration and installation matter.** Thermocouple placement, mechanical mounting of the IMU, wiring, electrical noise, and correct axis orientation can all affect measurements.
9. **Communications are monitored but not infallible.** Serial JSON validation, ROS QoS, and stale watchdogs help expose missing/corrupt data, but do not make a faulty sensor physically safe.

## 15. Source map

| Project area | Main implementation or documentation |
|---|---|
| Project overview and launch instructions | [README.md](../README.md) |
| Physical wiring, pins, serial fields, local failsafe | [ARCHITECTURE_AND_WIRING.md](./ARCHITECTURE_AND_WIRING.md), [ESP32 firmware](../firmware/esp32_machine_monitor/esp32_machine_monitor.ino) |
| Serial parsing and ROS publication | [esp32_serial_bridge.py](../machine_temperature_monitor/esp32_serial_bridge.py) |
| Simulation sensor and fault injection | [temperature_sensor.py](../machine_temperature_monitor/temperature_sensor.py), [simulation_system.launch.py](../launch/simulation_system.launch.py) |
| Temperature EMA, thresholds, safe reset, diagnostics | [temperature_monitor.py](../machine_temperature_monitor/temperature_monitor.py) |
| Vibration statistics and alerts | [vibration_monitor.py](../machine_temperature_monitor/vibration_monitor.py) |
| ML training and feature engineering | [ml_trainer.py](../machine_temperature_monitor/ml_trainer.py), [train_models.py](../ml/train_models.py), [generate_synthetic_data.py](../ml/generate_synthetic_data.py) |
| ML live inference and health classification | [ml_prediction_node.py](../machine_temperature_monitor/ml_prediction_node.py) |
| Adaptive model retraining | [adaptive_trainer.py](../machine_temperature_monitor/adaptive_trainer.py) |
| Real-data CSV collection | [data_collector_node.py](../machine_temperature_monitor/data_collector_node.py) |
| Dashboard persistence and controls | [dashboard_bridge.py](../machine_temperature_monitor/dashboard_bridge.py), [app.py](../dashboard/app.py) |
| Per-run CSV and verification plot | [evidence_logger.py](../machine_temperature_monitor/evidence_logger.py) |
| QoS and ROS message behavior | [DDS_AND_QOS.md](./DDS_AND_QOS.md), [qos_profiles.py](../machine_temperature_monitor/qos_profiles.py) |
| Model caveats and data provenance | [ml/README.md](../ml/README.md) |
