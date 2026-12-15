"""Porównanie progów, Isolation Forest, One-Class SVM i prognoz XGBoost."""
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from detect_anomalies import (FEATURES, VIBRATION, WINDOW, UTC_FORMAT, arguments, clean_training,
                              consecutive, load_windows, print_alert_report)

EXPERIMENT = Path(__file__).parent / "data/raw/anomalies_2026-12-05_simulated.csv"
TOR_METHODS = ("IF_TORS", "SVM_TORS")
SENSOR_GROUPS = {
    "AHT20": ["AHT20_temperature", "AHT20_humidity"],
    "BH1750": ["BH1750"],
    "ADXL345": VIBRATION,
}
METHODS = {
    "fixed": "Stałe progi", "change": "Przyrosty", "adaptive": "Progi adaptacyjne",
    "V1": "Isolation Forest V1", "V2": "Isolation Forest V2",
    "SVM_V1": "One-Class SVM V1", "SVM_V2": "One-Class SVM V2",
    "XGB_V1": "XGBoost V1", "XGB_V2": "XGBoost V2",
    "IF_TORS": "IF V2 (3 tory)", "SVM_TORS": "SVM V2 (3 tory)",
}
SETS = {"validation": "Walidacja", "test": "Test", "experiment": "Eksperyment"}


def move_last_minute(rows):
    # Przenosimy 12 pełnych okien tylko w symulacji. Zdarzenia zachowują swój czas.
    history = rows.tail(12).copy()
    history.index = pd.date_range(end=rows.index[0] - pd.Timedelta(seconds=5),
                                  periods=12, freq="5s", name=rows.index.name)
    return pd.concat([history, rows.iloc[:-12]])


def features(rows, join=None):
    # Nie porównujemy pomiarów po dwóch stronach luki.
    change = rows.diff().abs().loc[consecutive(rows)]
    if join is not None:
        # Na styku nagrań nie istnieje rzeczywisty przyrost ani prognoza.
        change = change.drop(index=join)
    median = rows.rolling("60s", closed="left", min_periods=12).median()
    local = (rows - median).abs().dropna()
    if local.empty:
        raise ValueError("Potrzeba co najmniej 13 kolejnych pełnych okien po 5 s.")
    return change, local


def svm_model():
    return make_pipeline(StandardScaler(), OneClassSVM(nu=0.01))


def train_models(raw, change, previous, extra):
    models = {}
    for version, data in [("V1", raw), ("V2", change)]:
        models[version] = IsolationForest(random_state=42).fit(data)
        if extra:
            models["SVM_" + version] = svm_model().fit(data)
    if extra:
        from xgboost import XGBRegressor

        # Osobny regresor dla każdego kanału. W V2 zachowujemy znak zmiany.
        for key, target in [("XGB_V1", raw), ("XGB_V2", raw - previous)]:
            tree = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1,
                                random_state=42, n_jobs=2)
            models[key] = MultiOutputRegressor(tree).fit(previous, target)
        models["SVM_TORS"] = {sensor: svm_model().fit(change[columns])
                              for sensor, columns in SENSOR_GROUPS.items()}
    models["IF_TORS"] = {sensor: IsolationForest(random_state=42).fit(change[columns])
                          for sensor, columns in SENSOR_GROUPS.items()}
    return models


def tor_scores(change, models):
    return pd.DataFrame({sensor: -models[sensor].score_samples(change[columns])
                         for sensor, columns in SENSOR_GROUPS.items()}, index=change.index)


def calibrate_tors(rows, models):
    change, local = features(rows)
    validation = tor_scores(change.loc[local.index], models)
    center = validation.median()
    scale = validation.quantile(0.99) - center
    # Przy zerowej rozpiętości pozostawiamy oryginalną skalę wyniku.
    return center, scale.replace(0, 1.0)


def scores(rows, center, scales, models, channel_file=None, join=None, tor_scaling=None):
    change, local = features(rows, join)
    distances = {"fixed": (rows - center).abs(), "change": change, "adaptive": local}
    channels = {key: (data / scales[key]).round(9) for key, data in distances.items()}
    if channel_file is not None:
        common = local.index.intersection(change.index)
        pd.concat(channels, axis=1).loc[common].to_csv(channel_file, date_format=UTC_FORMAT)
    result = pd.DataFrame({key: data.max(axis=1) for key, data in channels.items()})

    # W CSV wyższa wartość zawsze oznacza większą nietypowość.
    for version, data in [("V1", rows), ("V2", change)]:
        result.loc[data.index, version] = -models[version].score_samples(data)
    if "SVM_V1" in models:
        result["SVM_V1"] = -models["SVM_V1"].decision_function(rows)
        result.loc[change.index, "SVM_V2"] = -models["SVM_V2"].decision_function(change)
        previous = rows.shift().loc[change.index]
        for key in ("XGB_V1", "XGB_V2"):
            prediction = models[key].predict(previous)
            if key == "XGB_V2":
                prediction = previous + prediction
            error = (rows.loc[change.index] - prediction).abs()
            channels[key] = error / scales["change"]
            result[key] = channels[key].max(axis=1)
    for key, (tor_center, tor_scale) in (tor_scaling or {}).items():
        channels[key] = (tor_scores(change, models[key]) - tor_center) / tor_scale
        result[key] = channels[key].max(axis=1)
    return result, channels


def save_detector(path, models, center, scales, limits, tor_scaling=None):
    packages = ["numpy", "pandas", "scikit-learn", "joblib"]
    if "XGB_V1" in models:
        packages.append("xgboost")
    bundle = {
        "format": 1, "features": FEATURES, "window": WINDOW, "history": 12,
        "versions": {name: version(name) for name in packages},
        "models": models, "center": center, "scales": scales, "limits": limits,
    }
    if tor_scaling is not None:
        bundle["tor_scaling"] = tor_scaling
    # Przerwany zapis nie uszkodzi poprzedniego detektora.
    temporary = path.with_suffix(".tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(path)


def load_detector(path):
    """Wczytuj wyłącznie zaufane pliki joblib."""
    bundle = joblib.load(path)
    if (bundle.get("format") != 1 or bundle.get("features") != FEATURES
            or bundle.get("window") != WINDOW or bundle.get("history") != 12):
        raise ValueError("Niezgodny format, kanały lub okno detektora.")
    for name, saved in bundle["versions"].items():
        if version(name) != saved:
            raise ValueError(f"Zapis wymaga {name}=={saved}. Dopasuj wersję lub ponów trening.")
    # Starsze zapisy zawierały jedną parę parametrów dla W10.
    if isinstance(bundle.get("tor_scaling"), tuple):
        bundle["tor_scaling"] = {"IF_TORS": bundle["tor_scaling"]}
    return bundle


def predict_latest(bundle, windows):
    """Oceń ostatnie zamknięte okno. Wejście: średnie z 13 kolejnych okien UTC."""
    rows = windows.loc[:, bundle["features"]].tail(bundle["history"] + 1)
    if (len(rows) != 13 or not consecutive(rows).iloc[1:].all()
            or rows.isna().any().any() or rows.isin([float("inf"), -float("inf")]).any().any()):
        raise ValueError("Potrzeba 13 kolejnych kompletnych okien po 5 s.")
    values, channels = scores(rows, bundle["center"], bundle["scales"], bundle["models"],
                              tor_scaling=bundle.get("tor_scaling"))
    limits = bundle["limits"].loc[0.99]
    result = {key: {"score": float(value), "alarm": bool(value > limits[key])}
              for key, value in values.iloc[-1].items()}
    for key in TOR_METHODS:
        if key not in channels:
            continue
        result[key]["tory"] = {
            sensor: {"score": float(value), "alarm": bool(value > limits[key])}
            for sensor, value in channels[key].iloc[-1].items()
        }
    return result


def save_results(name, rows, values, limits, out, channels):
    shared = values.dropna()
    rows["common"] = rows.index.isin(shared.index)
    summary = []
    for key in values:
        rows[key + "_score"] = values[key]
        rows[key + "_alarm"] = values[key].astype("Float64") > limits.loc[0.99, key]
        for q, limit in limits[key].items():
            alerts = shared[shared[key] > limit]
            series = (~consecutive(alerts)).sum()
            summary.append([name, key, q, len(shared), len(alerts), series])
    for key in TOR_METHODS:
        if key not in channels:
            continue
        available = values[key].dropna().index
        for sensor, score in channels[key].loc[available].items():
            prefix = f"{key}_{sensor}"
            rows[prefix + "_score"] = score
            rows[prefix + "_alarm"] = score.reindex(rows.index).astype("Float64") > limits.loc[0.99, key]
    rows.to_csv(out / f"{name}.csv", date_format=UTC_FORMAT)
    return summary


def comparison(summary):
    table = summary[summary["quantile"] == 0.99].set_index(["method", "dataset"])
    keys = list(table.index.unique("method"))
    print("\nPORÓWNANIE  |  próg z 99. percentyla walidacji  |  okno 5 s")
    print("W komórkach: okna z alarmem / liczba serii")
    header = f"{'    Metoda':24}"
    labels = SETS.copy()
    if "replay" in table.index.get_level_values("dataset"):
        labels["experiment"] = "Oryginał"
        labels["replay"] = "Symulacja"
    for dataset, label in labels.items():
        total = table.loc[(keys[0], dataset), "windows"]
        header += f"{label + ' (' + str(total) + ')':>18}"
    print(header)
    print("-" * len(header))
    for number, key in enumerate(keys, 1):
        line = f"{number:2}. {METHODS[key]:20}"
        for dataset in labels:
            row = table.loc[(key, dataset)]
            line += f"{int(row.alarms):11} / {int(row.series):<4}"
        print(line.rstrip())
    return keys


def report(key, rows, values, channels, limits, full, paginate=False):
    score = values[key].dropna() if full else values.dropna()[key]
    sign, op = (-1, "<") if key in ("V1", "V2") else (1, ">")
    print(f"\n{METHODS[key]}  |  {'dostępne' if full else 'wspólne'} okna"
          f"  |  alarm przy score {op} {sign * limits[key]:.6f}")
    data = rows.loc[score.index].assign(score=sign * score, anomaly=score > limits[key])
    if key in TOR_METHODS:
        active = channels[key].loc[score.index] > limits[key]
        marks = pd.DataFrame({column: active[sensor] for sensor, columns in SENSOR_GROUPS.items()
                              for column in columns})
        print_alert_report(data, None, marks, "tor czujnika przekroczył próg alarmowy", paginate)
        return
    # Dla IF i SVM nawiasy są tylko wskazówką, nie wyjaśnieniem decyzji modelu.
    rule = {"V1": "fixed", "V2": "change", "SVM_V1": "fixed", "SVM_V2": "change"}.get(key, key)
    legend = {"fixed": "poziom poza stałym przedziałem", "change": "duża zmiana w 5 s",
              "adaptive": "odchylenie od mediany z minuty"}.get(rule, "duży błąd prognozy")
    if key != rule:
        legend += " (pomocnicza reguła, nie przyczyna alarmu modelu)"
    print_alert_report(data, None, channels[rule] > limits[rule], legend, paginate)


def main():
    parser = arguments("results/study", __doc__, required=False)
    parser.add_argument("--extra", action="store_true", help="Wszystkie modele (domyślnie)")
    parser.add_argument("--load", type=Path, help="Wczytaj własny zapis .joblib bez treningu")
    parser.add_argument("--basic", action="store_true", help="Tylko reguły i Isolation Forest")
    parser.add_argument("--report", choices=METHODS)
    args = parser.parse_args()
    replay = args.experiment is None
    args.experiment = args.experiment or EXPERIMENT
    if not args.experiment.is_file():
        parser.error(f"Brak {args.experiment}. Podaj --experiment ze ścieżką do CSV.")
    if args.basic and (args.extra or (args.report or "").startswith(("SVM", "XGB"))):
        parser.error("Wybrano rozszerzony model. Usuń --basic.")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    print(f"Nagranie: {args.experiment.name}")
    tor_scaling = None
    if args.load:
        bundle = load_detector(args.load)
        models = bundle["models"]
        center, scales, limits = bundle["center"], bundle["scales"], bundle["limits"]
        tor_scaling = bundle.get("tor_scaling")
        if args.report in TOR_METHODS and args.report not in (tor_scaling or {}):
            parser.error(f"Ten zapis nie zawiera {args.report}. Uruchom trening bez --load.")
        if args.basic and "SVM_V1" in models:
            parser.error("Wybierz zapis podstawowy albo usuń --basic.")
        if "SVM_V1" not in models and (args.extra or (args.report or "").startswith(("SVM", "XGB"))):
            parser.error("Zapis podstawowy nie zawiera SVM i XGBoost.")
        print(f"Wczytano {args.load} bez treningu i kalibracji.")
    else:
        train = load_windows(args.data_dir / "train.csv")
        print("Kanały: temperatura, wilgotność, światło, RMS, MAX")
        clean = clean_training(train)
        change, local = features(clean)
        raw = clean.loc[local.index]
        change = change.loc[local.index]
        previous = clean.shift().loc[local.index]
        print(f"Trening: {len(train)} okien, po filtrze {len(clean)}, wspólne {len(raw)}")
        center = raw.median()
        scales = pd.DataFrame({"fixed": (raw - center).abs().quantile(0.995),
                               "change": change.quantile(0.995), "adaptive": local.quantile(0.995)})
        # Osobny filtr panelu nie zmienia skal używanych w porównaniu metod.
        scales["panel_change"] = scales["change"]
        scales.loc["AHT20_humidity", "panel_change"] = change["AHT20_humidity"].quantile(0.999)
        if (scales <= 0).any().any():
            raise ValueError("Zerowa skala kanału. Sprawdź zmienność danych treningowych.")
        print("Uczę modele i porównuję wyniki...", flush=True)
        try:
            models = train_models(raw, change, previous, not args.basic)
        except ModuleNotFoundError as error:
            parser.error(f"{error}. Uruchom: python -m pip install xgboost lub użyj --basic")

    scales.assign(center=center).to_csv(out / "scales.csv")
    results = {}
    summary = []
    # Walidacja zawsze pierwsza. Pozostałe pliki korzystają z tych samych progów.
    for name, path in [("validation", args.data_dir / "validation.csv"),
                       ("test", args.data_dir / "test.csv"), ("experiment", args.experiment)]:
        rows = load_windows(path)
        if name == "validation" and not args.load:
            tor_scaling = {key: calibrate_tors(rows, models[key])
                               for key in TOR_METHODS if key in models}
        values, channels = scores(rows, center, scales, models, out / f"{name}_channels.csv",
                                  tor_scaling=tor_scaling)
        if name == "validation":
            if not args.load:
                limits = values.dropna().quantile([0.98, 0.99, 0.995])
                target = out / ("basic.joblib" if args.basic else "detector.joblib")
                save_detector(target, models, center, scales, limits, tor_scaling)
                print(f"Zapisano detektor: {target}")
            limits.to_csv(out / "thresholds.csv", index_label="quantile")
        summary.extend(save_results(name, rows, values, limits, out, channels))
        results[name] = rows, values, channels

    if replay:
        original = results["experiment"][0].loc[:, FEATURES]
        if len(original) < 14 or not consecutive(original).iloc[1:].all():
            parser.error("Symulacja wymaga ciągłych okien. Użyj --experiment z plikiem źródłowym.")
        join = original.index[0]
        rows = move_last_minute(original)
        values, channels = scores(rows, center, scales, models, out / "replay_channels.csv", join,
                                  tor_scaling=tor_scaling)
        rows["source_time"] = original.index[-12:].append(original.index[:-12])
        rows["warmup"] = rows.index < join
        rows["join"] = rows.index == join
        # Historia służy wyłącznie do obliczenia mediany.
        values.loc[rows["warmup"]] = float("nan")
        replay_summary = save_results("replay", rows, values, limits, out, channels)
        results["replay"] = rows, values, channels

    columns = ["dataset", "method", "quantile", "windows", "alarms", "series"]
    summary = pd.DataFrame(summary, columns=columns)
    summary.to_csv(out / "summary.csv", index=False)
    dataset = "experiment"
    if replay:
        extra = pd.DataFrame(replay_summary, columns=columns)
        extra.to_csv(out / "replay_summary.csv", index=False)
        summary = pd.concat([summary, extra], ignore_index=True)
        dataset = "replay"
        print("SYMULACJA | Ostatnie 60 s na początku jako historia dla mediany.")
        print("Wspólny zakres pomija pierwszy pomiar po połączeniu (brak przyrostu).")
        print("Oryginał = kolejność nagrania. Symulacja korzysta z późniejszych pomiarów.")
    keys = comparison(summary)
    print(f"\nWyniki CSV: {out.resolve()}")
    if args.report:
        report(args.report, *results[dataset], limits.loc[0.99], False)
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return

    full = False
    while True:
        label = "Symulacja z końcową minutą na początku" if dataset == "replay" else SETS[dataset]
        print(f"\n{label} | {'wszystkie dostępne' if full else 'wspólne'} okna")
        print(f"1–{len(keys)} raport | W walidacja | T test | E eksperyment")
        if replay:
            print("M symulacja | E oryginalna kolejność")
        print("Z zmień zakres okien | P porównanie | 0 wyjście")
        try:
            choice = input("Wybór > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if choice in ("0", "q"):
            break
        if choice in ("w", "t", "e"):
            dataset = {"w": "validation", "t": "test", "e": "experiment"}[choice]
        elif choice == "m" and replay:
            dataset = "replay"
        elif choice == "z":
            full = not full
        elif choice == "p":
            comparison(summary)
        elif choice in map(str, range(1, len(keys) + 1)):
            key = keys[int(choice) - 1]
            report(key, *results[dataset], limits.loc[0.99], full, paginate=True)
        else:
            print("Wybierz pozycję z menu.")


if __name__ == "__main__":
    main()
