# IoT Sensor Anomaly Detection System

An end-to-end IoT monitoring solution leveraging multiple ESP32 edge nodes, a central server, machine learning anomaly detection models, and an interactive web HMI dashboard.

The local dashboard supports live MQTT and CSV playback. See
[Opis kodu i integracji z MQTT](opis_kodu.md) (Polish).

## Local dashboard

See [webpanel/README.md](webpanel/README.md) for setup and MQTT configuration.
Run `python webpanel/panel.py` from the repository root.

## Target System Architecture

- **ESP32 Nodes**: Three microcontrollers equipped with distinct sensors (Temperature, Light, Vibration) streaming environmental and operational data.
- **Central Server**: Receives incoming telemetry, handles persistence, and feeds data into the analytics engine.
- **Anomaly Detection Model**: Evaluates sensor metrics to identify deviations from normal operational baselines.
- **Web Dashboard (HMI)**: Real-time visualization of device states, anomaly alerts, logs, automated email notifications, and reporting tools.

## Data Flow

ESP32 Nodes -> Server Backend -> AI Model Inference -> Web Application Dashboard

## Methodology and Research Goal

- **Training Strategy**: Semi-supervised/unsupervised learning trained on real baseline data (normal operation) combined with simulated anomalies for robustness testing.
- **Feature Engineering**: The baseline uses five channel means. The comparison also evaluates changes and local deviations.
- **Research Objective**: Comparative evaluation of different machine learning models (e.g., Isolation Forest, Autoencoders, One-Class SVM) for performance, detection latency, and accuracy in industrial anomaly detection.

## Compare all eleven methods

```sh
python -m pip install pandas scikit-learn joblib xgboost
python compare_features.py
```

All detectors use temperature, humidity, light, acceleration RMS and acceleration MAX.
The menu shows both chronological results (E) and a separate replay (M) using
the last minute as initial history. The replay uses future observations.
Use P to compare, 1-11 to inspect a report and 0 to exit. Methods 10 (`IF_TORS`) and
11 (`SVM_TORS`) fit separate models for AHT20, BH1750 and ADXL345. Both report
which sensors triggered. The basic mode excludes SVM and XGBoost.

To train all methods and inspect W11 in chronological order, run

```sh
python -X utf8 compare_features.py --experiment data/raw/anomalies_2026-12-05_simulated.csv --report SVM_TORS
```

This saves `results/study/detector.joblib`. Older files need retraining to include W11.

## Run the offline Isolation Forest prototype

```sh
python -m pip install pandas scikit-learn joblib
python detect_anomalies.py
```

The script averages each of the five sensor channels in five-second windows based on
server receive time. It skips incomplete windows and the edge windows of each split.
During training it excludes windows above the training set's 99.5th percentile for
either vibration feature. It sets the alarm threshold at the first percentile of
the original validation scores. Lower scores indicate more unusual observations.

`results/validation_scores.csv` contains the UTC timestamp, features, score, alarm
flag and model ID. `results/isolation_forest.joblib` contains the fitted model and
its scoring configuration.

To evaluate a separate recording with the same model and threshold, run
`python detect_anomalies.py --experiment anomalies.csv`. This also writes
`results/experiment_scores.csv`. Each run retrains on the original training split.
The comparison script evaluates the test split after calibration.

The terminal shows the alert intervals for the experiment if one is supplied,
or for validation otherwise. Each interval lists all its flagged windows in
local time, with five sensor values and the model score. A missing window or
a window without an alert starts a new interval at the next alert.
