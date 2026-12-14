import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

LABELS = {
    "AHT20_temperature": "Temp. °C",
    "AHT20_humidity": "Wilg. %",
    "BH1750": "Światło lx",
    "ADXL345_accel_rms": "RMS m/s²",
    "ADXL345_accel_max": "MAX m/s²",
}
FEATURES = list(LABELS)
WINDOW = "5s"
VIBRATION = ["ADXL345_accel_rms", "ADXL345_accel_max"]
STEP = pd.Timedelta(WINDOW)
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def arguments(output, description=None, required=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data/partitioned")
    parser.add_argument("--experiment", type=Path, required=required)
    parser.add_argument("--output-dir", type=Path, default=Path(output))
    return parser


def clean_training(rows):
    vib = rows[VIBRATION]
    return rows[(vib <= vib.quantile(0.995)).all(axis=1)]


def consecutive(rows):
    return rows.index.to_series().diff() == STEP


def load_windows(path):
    data = pd.read_csv(path, usecols=["received_at", "sensor", "value"])
    data = data[data["sensor"].isin(FEATURES)].copy()
    data["received_at"] = pd.to_datetime(data["received_at"], utc=True).dt.floor(WINDOW)
    data["value"] = data["value"].replace([float("inf"), -float("inf")], float("nan"))
    windows = data.pivot_table(index="received_at", columns="sensor", values="value", aggfunc="mean")

    # Okna na brzegach pliku mogą obejmować tylko część pięciu sekund.
    windows = windows.reindex(columns=FEATURES).iloc[1:-1].dropna()
    if windows.empty:
        raise ValueError(f"{path}: brak pełnych okien dla {len(FEATURES)} kanałów.")
    return windows


def print_alert_report(rows, training, marks=None, legend=None, paginate=False):
    channels = FEATURES
    alerts = rows.loc[rows["anomaly"], [*channels, "score"]]
    print("\n" + "=" * 76)
    print(f"RAPORT ALARMÓW | {len(alerts)}/{len(rows)} okien z alarmem")
    print("=" * 76)
    if alerts.empty:
        print("Brak alarmów.")
        return

    if marks is None:
        lower, upper = training.quantile(0.005), training.quantile(0.995)
        marks = (alerts[channels] < lower) | (alerts[channels] > upper)
        legend = "poziom poza środkowymi 99% treningu"
    print(f"[wartość] = {legend}")
    for channel in channels:
        alerts[channel] = [
            f"[{value:.4f}]" if marked else f"{value:.4f} "
            for value, marked in zip(alerts[channel], marks.loc[alerts.index, channel])
        ]
    # Przerwa w czasie rozdziela alarmy, również gdy w danych brakuje okna.
    groups = (~consecutive(alerts)).cumsum()
    total = groups.nunique()
    print(f"Przedziały alarmowe: {total} | Czas lokalny komputera")
    for number, group in alerts.groupby(groups):
        start = group.index[0].to_pydatetime().astimezone()
        end = (group.index[-1] + STEP).to_pydatetime().astimezone()
        print(f"\nAlarm {number} | {start:%Y-%m-%d %H:%M:%S %z} → "
              f"{end:%Y-%m-%d %H:%M:%S %z} (koniec ostatniego okna) | liczba okien: {len(group)}")
        table = group.rename(columns={**LABELS, "score": "Score"})
        table.insert(0, "Czas", group.index.map(
            lambda t: t.to_pydatetime().astimezone().strftime("%H:%M:%S %z")
        ))
        print(table.to_string(index=False, max_rows=None, formatters={"Score": "{:.6f}".format}))
        if paginate and number < total:
            try:
                while True:
                    choice = input(f"Enter: alarm {number + 1} z {total} | 0: menu > ").strip()
                    if choice == "0":
                        return
                    if not choice:
                        break
            except (KeyboardInterrupt, EOFError):
                return


def main():
    args = arguments("results", required=False).parse_args()
    train = load_windows(args.data_dir / "train.csv")
    training = clean_training(train)
    validation = load_windows(args.data_dir / "validation.csv")
    model = IsolationForest(random_state=42).fit(training)
    print(f"Trening: {len(training)}/{len(train)} okien")

    results = {"validation": validation}
    if args.experiment:
        results["experiment"] = load_windows(args.experiment)
    for rows in results.values():
        rows["score"] = model.score_samples(rows)
    threshold = float(validation["score"].quantile(0.01))
    print(f"Alarm przy score < {threshold:.6f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "features": list(training.columns), "window": WINDOW, "threshold": threshold}
    bundle["model_id"] = f"iforest-{joblib.hash(bundle)[:12]}"
    joblib.dump(bundle, args.output_dir / "isolation_forest.joblib")

    for name, rows in results.items():
        rows["anomaly"] = rows["score"] < threshold
        rows["model_id"] = bundle["model_id"]
        rows.to_csv(args.output_dir / f"{name}_scores.csv", date_format=UTC_FORMAT)
        print(f"{name}: {rows['anomaly'].sum()}/{len(rows)} okien z alarmem")

    print_alert_report(results.get("experiment", validation), training)


if __name__ == "__main__":
    main()
