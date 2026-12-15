# IoT Sensor Anomaly Detection System

An end-to-end IoT monitoring solution leveraging multiple ESP32 edge nodes, a central server, machine learning anomaly detection models, and an interactive web HMI dashboard.

## System Architecture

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

## Compare all ten methods

```sh
python -m pip install pandas scikit-learn joblib xgboost
python compare_features.py
```

All detectors use temperature, humidity, light, acceleration RMS and acceleration MAX.
The menu shows both chronological results (E) and a separate replay (M) using
the last minute as initial history. The replay uses future observations.
Use P to compare, 1-10 to inspect a report and 0 to exit. Method 10 (`IF_TORS`)
fits a separate Isolation Forest to each sensor and reports which sensors triggered.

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
