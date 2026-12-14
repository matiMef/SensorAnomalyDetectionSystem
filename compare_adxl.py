import pandas as pd

from detect_anomalies import UTC_FORMAT, VIBRATION, arguments, consecutive, load_windows


def vibration(path):
    data = load_windows(path)[VIBRATION]
    data.columns = ["RMS", "MAX"]
    changes = data.diff().abs().add_prefix("delta_")
    return pd.concat([data, changes], axis=1).loc[consecutive(data)]


def main():
    parser = arguments("results/comparison", "ADXL345: poziom i zmiana w oknach 5 s")
    parser.add_argument("--shocks", nargs=2, default=["19:16:25", "19:16:55"], help="Od do (UTC)")
    parser.add_argument("--quiet", nargs=2, default=["19:21", "19:24"], help="Od do (UTC)")
    args = parser.parse_args()

    train = vibration(args.data_dir / "train.csv")
    validation = vibration(args.data_dir / "validation.csv")
    data = vibration(args.experiment)
    shocks = data.between_time(*args.shocks, inclusive="left")
    quiet = data.between_time(*args.quiet, inclusive="left")
    if shocks.empty or quiet.empty or not shocks.index.intersection(quiet.index).empty:
        parser.error("Podaj dwa rozłączne zakresy UTC z pomiarami.")
    data["segment"] = "other"
    data.loc[shocks.index, "segment"] = "shocks_candidate"
    data.loc[quiet.index, "segment"] = "quiet_candidate"
    print("Wstrząsy i spokojniejszy fragment to przybliżone zakresy UTC, koniec wyłączny.")
    print("Wstrząsy:", *args.shocks, "| Spokojniej:", *args.quiet)
    print("Percentyl   Cecha        Próg m/s²    Walidacja    Wstrząsy    Spokojniej")
    for p in (99.5, 99, 97.5):
        for column, limit in train.quantile(p / 100).items():
            data[f"{column}_p{p}_alarm"] = data[column] > limit
            print(f"{p:9}   {column:10} {limit:11.6f}", end="")
            for group in (validation, shocks, quiet):
                count = (group[column] > limit).sum()
                print(f"{str(count) + '/' + str(len(group)):>13}", end="")
            print()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{args.experiment.stem}_adxl.csv"
    data.to_csv(path, date_format=UTC_FORMAT)
    print("Wyniki UTC:", path)


if __name__ == "__main__":
    main()
