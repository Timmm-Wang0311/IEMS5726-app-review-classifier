"""Compare the saved classifiers on the held-out review test split."""

import argparse
import csv
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import joblib
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

from train_baseline import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR as BASELINE_DIR, ROOT, evaluate
from train_lstm import ReviewLSTM, encode_review, pad_reviews


MODEL_NAMES = {
    "tfidf_logistic_regression": "TF-IDF + Logistic Regression",
    "lstm": "LSTM",
    "minilm": "MiniLM + Logistic Regression",
}
PLOT_MODEL_NAMES = {
    "tfidf_logistic_regression": "TF-IDF + logistic regression",
    "lstm": "LSTM",
    "minilm": "MiniLM + logistic regression",
}


@torch.inference_mode()
def predict_lstm(checkpoint: dict, reviews: list[str]) -> list[str]:
    metadata = checkpoint["validation"]
    labels = metadata["labels"]
    vocabulary = checkpoint["vocabulary"]
    model = ReviewLSTM(len(vocabulary), len(labels), **metadata["model_settings"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    predicted = []
    batch_size = metadata["batch_size"]
    for start in range(0, len(reviews), batch_size):
        sequences = [
            encode_review(review, vocabulary, metadata["max_tokens"])
            for review in reviews[start : start + batch_size]
        ]
        tokens, lengths = pad_reviews(sequences)
        indices = model(tokens, lengths).argmax(dim=1).tolist()
        predicted.extend(labels[index] for index in indices)
    return predicted


def paired_bootstrap_macro_f1(
    actual: list[str], baseline: list[str], minilm: list[str], labels: list[str],
    draws: int = 10_000, seed: int = 5726,
) -> dict:
    """Estimate uncertainty in MiniLM minus TF-IDF Macro-F1 on paired reviews."""
    label_ids = {label: index for index, label in enumerate(labels)}
    class_count = len(labels)
    truth = np.array([label_ids[label] for label in actual], dtype=np.intp)
    baseline_codes = truth * class_count + [label_ids[label] for label in baseline]
    minilm_codes = truth * class_count + [label_ids[label] for label in minilm]
    strata = [np.flatnonzero(truth == label_id) for label_id in range(class_count)]

    def macro_f1(codes: np.ndarray) -> float:
        matrix = np.bincount(codes, minlength=class_count**2).reshape(class_count, class_count)
        denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
        scores = np.divide(
            2 * matrix.diagonal(), denominator,
            out=np.zeros(class_count), where=denominator > 0,
        )
        return float(scores.mean())

    rng = np.random.default_rng(seed)
    differences = np.empty(draws)
    for draw in range(draws):
        sample = np.concatenate([rng.choice(rows, size=rows.size) for rows in strata])
        differences[draw] = macro_f1(minilm_codes[sample]) - macro_f1(baseline_codes[sample])
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return {
        "comparison": "minilm_minus_tfidf_macro_f1",
        "point_difference": macro_f1(minilm_codes) - macro_f1(baseline_codes),
        "percentile_95_ci": [float(lower), float(upper)],
        "resampling": "paired within true class",
        "draws": draws,
        "seed": seed,
    }


def plot_confusion_matrices(results: dict, labels: list[str], size: int, path: Path) -> None:
    figure = Figure(figsize=(4.1 * len(results) + 1.1, 4.75), facecolor="white")
    figure.set_layout_engine("constrained", h_pad=0.12, w_pad=0.12)
    axes = figure.subplots(1, len(results), sharex=True, sharey=True)
    label_ticks = range(len(labels))
    x_labels = [label.replace("_", "\n").capitalize() for label in labels]
    y_labels = [label.replace("_", " ").capitalize() for label in labels]
    for axis, (key, result) in zip(axes, results.items(), strict=True):
        name = PLOT_MODEL_NAMES[key]
        counts = result["confusion_matrix"]
        shares = []
        for row in counts:
            total = sum(row)
            shares.append([count / total if total else 0.0 for count in row])

        image = axis.imshow(shares, vmin=0, vmax=1, cmap="Blues")
        axis.set_title(f"{name}\nMacro-F1 {result['macro_f1']:.3f}", loc="left", pad=11, fontsize=12)
        axis.set_xticks(label_ticks, labels=x_labels)
        axis.set_yticks(label_ticks, labels=y_labels)
        axis.tick_params(length=0, labelsize=10)
        for row, share_row in enumerate(shares):
            for column, share in enumerate(share_row):
                axis.text(
                    column,
                    row,
                    f"{counts[row][column]}\n{share:.0%}",
                    ha="center",
                    va="center",
                    color="white" if share >= 0.72 else "black",
                    fontsize=10,
                )

    axes[0].set_ylabel("True label")
    figure.supxlabel("Predicted label")
    figure.suptitle(f"Held-out test set · {size} reviews", fontsize=15, fontweight="bold")
    figure.colorbar(
        image,
        ax=axes,
        shrink=0.85,
        label="Share within true class",
        format=PercentFormatter(xmax=1),
    )
    figure.savefig(path, dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-data", type=Path, default=DEFAULT_DATA_DIR / "test.csv")
    parser.add_argument("--baseline-model", type=Path, default=BASELINE_DIR / "model.joblib")
    parser.add_argument("--lstm-model", type=Path, required=True)
    parser.add_argument("--minilm-model", type=Path, help="Directory produced by train_minilm.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "evaluation")
    args = parser.parse_args()
    torch.set_num_threads(2)

    test_bytes = args.test_data.read_bytes()
    reader = csv.DictReader(StringIO(test_bytes.decode("utf-8"), newline=""))
    if not {"review_id", "review", "label"}.issubset(reader.fieldnames or []):
        raise ValueError("The test CSV must contain review_id, review, and label columns.")
    rows = list(reader)
    if not rows:
        raise ValueError("The test CSV contains no reviews.")
    reviews = [row["review"] for row in rows]
    actual = [row["label"] for row in rows]

    baseline_bytes = args.baseline_model.read_bytes()
    lstm_bytes = args.lstm_model.read_bytes()
    baseline = joblib.load(BytesIO(baseline_bytes))
    checkpoint = torch.load(BytesIO(lstm_bytes), map_location="cpu", weights_only=True)
    labels = checkpoint["validation"]["labels"]
    if set(baseline.classes_) != set(labels):
        raise ValueError("The checkpoints must predict the same classes.")
    if set(actual).difference(labels):
        raise ValueError("The test split contains a label absent from the checkpoints.")

    baseline_predictions = baseline.predict(reviews).tolist()
    lstm_predictions = predict_lstm(checkpoint, reviews)
    prediction_columns = {
        "baseline_prediction": baseline_predictions,
        "lstm_prediction": lstm_predictions,
    }
    results = {
        "tfidf_logistic_regression": evaluate(actual, baseline_predictions, labels),
        "lstm": evaluate(actual, lstm_predictions, labels),
    }
    checksums = {
        "test_csv": hashlib.sha256(test_bytes).hexdigest(),
        "baseline_checkpoint": hashlib.sha256(baseline_bytes).hexdigest(),
        "lstm_checkpoint": hashlib.sha256(lstm_bytes).hexdigest(),
    }
    if args.minilm_model is not None:
        # Keep the direct script entry point and avoid loading ONNX for two-model comparisons.
        sys.path.insert(0, str(ROOT))
        from application.minilm import MiniLMClassifier

        minilm = MiniLMClassifier(args.minilm_model)
        if set(minilm.classes_) != set(labels):
            raise ValueError("The MiniLM checkpoint must predict the same classes.")
        minilm_predictions = minilm.predict(reviews).tolist()
        results["minilm"] = evaluate(actual, minilm_predictions, labels)
        prediction_columns["minilm_prediction"] = minilm_predictions
        for name in ("classifier.joblib", "model.onnx", "tokenizer.json"):
            with (args.minilm_model / name).open("rb") as source:
                checksums[f"minilm/{name}"] = hashlib.file_digest(source, "sha256").hexdigest()

    metrics = {
        "split": "test",
        "test_rows": len(rows),
        "labels": labels,
        "lstm_epoch": checkpoint["validation"]["best_epoch"],
        "sha256": checksums,
        "models": results,
    }
    if "minilm_prediction" in prediction_columns:
        metrics["macro_f1_bootstrap"] = paired_bootstrap_macro_f1(
            actual, baseline_predictions, prediction_columns["minilm_prediction"], labels,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=args.output_dir))
    plot_confusion_matrices(results, labels, len(rows), run_dir / "test_confusion_matrices.png")
    with (run_dir / "test_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("review_id", "true_label", *prediction_columns))
        writer.writerows(
            zip(
                (row["review_id"] for row in rows),
                actual,
                *prediction_columns.values(),
                strict=True,
            )
        )
    (run_dir / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Test reviews: {len(rows)}")
    for key, result in results.items():
        print(f"{MODEL_NAMES[key]}: accuracy={result['accuracy']:.4f}, macro_f1={result['macro_f1']:.4f}")
    print(f"Artifacts: {run_dir}")


if __name__ == "__main__":
    main()
