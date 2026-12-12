"""Plot the cleaned class counts and learning curves from a saved LSTM run."""

import argparse
import csv
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter


ROOT = Path(__file__).resolve().parents[1]
LABEL_NAMES = {
    "bug_report": "Bug report",
    "feature_request": "Feature request",
    "user_experience": "User experience",
    "rating": "Rating",
}
SPLITS = (
    ("train", "Training", "#285570"),
    ("validation", "Validation", "#5c9d93"),
    ("test", "Test", "#deac73"),
)


def plot_class_distribution(tables: dict, output: Path) -> None:
    figure = Figure(figsize=(8.8, 4.1))
    figure.set_layout_engine("constrained", h_pad=0.12, w_pad=0.16)
    axis = figure.subplots()
    positions = range(len(LABEL_NAMES))
    totals = [0] * len(LABEL_NAMES)
    for key, name, color in SPLITS:
        split = tables[key]
        counts = [split["by_label"][label] for label in LABEL_NAMES]
        bars = axis.barh(
            positions, counts, left=totals, height=0.58, color=color,
            label=f"{name} ({split['rows']:,})",
        )
        totals = [total + count for total, count in zip(totals, counts, strict=True)]

    axis.set_yticks(positions, labels=list(LABEL_NAMES.values()))
    axis.invert_yaxis()
    axis.bar_label(bars, labels=[f"{total:,}" for total in totals], padding=5)
    axis.set_xlim(0, 1.16 * max(totals))
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.set_xlabel("Number of reviews")
    axis.set_title(
        f"Class distribution after cleaning · {sum(totals):,} reviews", loc="left", weight="bold"
    )
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#e0e7ec")
    axis.tick_params(axis="y", length=0)
    axis.spines[["top", "right", "left"]].set_visible(False)
    figure.legend(loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(output, dpi=220)


def plot_lstm_history(rows: list[dict], output: Path) -> None:
    epochs = [int(row["epoch"]) for row in rows]
    train_loss = [float(row["train_loss"]) for row in rows]
    validation_loss = [float(row["validation_loss"]) for row in rows]
    macro_f1 = [float(row["validation_macro_f1"]) for row in rows]
    accuracy = [float(row["validation_accuracy"]) for row in rows]
    best_index = max(range(len(epochs)), key=macro_f1.__getitem__)
    best_epoch = epochs[best_index]

    figure = Figure(figsize=(11.4, 4.5))
    figure.set_layout_engine("constrained", h_pad=0.12, w_pad=0.16)
    loss_axis, score_axis = figure.subplots(1, 2)
    figure.suptitle("LSTM training and validation", fontsize=15, weight="bold")

    loss_axis.plot(epochs, train_loss, "o-", color="#285570", label="Training loss")
    loss_axis.plot(epochs, validation_loss, "s-", color="#ae6035", label="Validation loss")
    loss_axis.set_title("Learning curves", loc="left")
    loss_axis.set_ylabel("Weighted cross-entropy")

    score_axis.plot(epochs, macro_f1, "o-", color="#285570", label="Validation Macro-F1")
    score_axis.plot(epochs, accuracy, "s-", color="#407f77", label="Validation accuracy")
    score_axis.scatter(
        best_epoch, macro_f1[best_index], s=86, facecolor="white", edgecolor="#285570", zorder=5
    )
    score_axis.set_title("Validation scores", loc="left")
    score_axis.set_ylim(0, 1)
    score_axis.yaxis.set_major_formatter(PercentFormatter(1.0))

    for axis in (loss_axis, score_axis):
        axis.axvline(
            best_epoch, color="#687582", linestyle="--", label=f"Selected epoch {best_epoch}", zorder=1
        )
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e0e7ec")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, loc="best")
    figure.savefig(output, dpi=220)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-summary", type=Path, default=ROOT / "data" / "processed" / "summary.json")
    parser.add_argument("--lstm-history", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "report")
    args = parser.parse_args()

    summary = json.loads(args.data_summary.read_text(encoding="utf-8"))
    with args.lstm_history.open(encoding="utf-8", newline="") as source:
        history = list(csv.DictReader(source))
    if not history:
        parser.error("--lstm-history must contain at least one epoch.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_class_distribution(summary["tables"], args.output_dir / "review_class_distribution.png")
    plot_lstm_history(history, args.output_dir / "lstm_learning_curves.png")
    print(f"Figures: {args.output_dir}")


if __name__ == "__main__":
    main()
