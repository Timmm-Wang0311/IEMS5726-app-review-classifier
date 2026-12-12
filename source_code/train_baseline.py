"""Train a TF-IDF logistic regression baseline and evaluate on validation data."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts" / "baseline"


def load_reviews(path: Path) -> tuple[list[str], list[str]]:
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if not {"review", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must contain review and label columns.")
        rows = list(reader)

    if not rows:
        raise ValueError(f"{path} contains no reviews.")
    return [row["review"] for row in rows], [row["label"] for row in rows]


def evaluate(actual: list[str], predicted, labels: list[str]) -> dict:
    report = classification_report(
        actual, predicted, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": report["macro avg"]["f1-score"],
        "by_label": {label: report[label] for label in labels},
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    train_reviews, train_labels = load_reviews(args.data_dir / "train.csv")
    validation_reviews, validation_labels = load_reviews(args.data_dir / "validation.csv")
    labels = sorted(set(train_labels))
    if set(validation_labels).difference(labels):
        raise ValueError("The validation split contains a label absent from training.")

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    model.fit(train_reviews, train_labels)

    majority_label = Counter(train_labels).most_common(1)[0][0]
    metrics = {
        "split": "validation",
        "train_rows": len(train_reviews),
        "validation_rows": len(validation_reviews),
        "labels": labels,
        "majority_label": majority_label,
        "majority_class": evaluate(
            validation_labels, [majority_label] * len(validation_labels), labels
        ),
        "tfidf_logistic_regression": evaluate(
            validation_labels, model.predict(validation_reviews), labels
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".baseline-", dir=args.output_dir) as temporary:
        staging = Path(temporary)
        model_path = staging / "model.joblib"
        metrics_path = staging / "validation_metrics.json"
        joblib.dump(model, model_path, compress=3)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        model_path.replace(args.output_dir / model_path.name)
        metrics_path.replace(args.output_dir / metrics_path.name)

    print(f"Validation reviews: {len(validation_reviews)}")
    for name in ("majority_class", "tfidf_logistic_regression"):
        result = metrics[name]
        print(f"{name}: accuracy={result['accuracy']:.4f}, macro_f1={result['macro_f1']:.4f}")
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()
