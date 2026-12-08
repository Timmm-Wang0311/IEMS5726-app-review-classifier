"""Train a balanced logistic regression head on frozen sentence embeddings."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile, copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import joblib
from sklearn.linear_model import LogisticRegression

from application.minilm import BATCH_SIZE, MAX_TOKENS, MiniLMEncoder
from source_code.train_baseline import DEFAULT_DATA_DIR, ROOT, evaluate, load_reviews


DEFAULT_OUTPUT_DIR = ROOT / "artifacts" / "minilm-training"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ENCODER_FILES = {
    "model.onnx": (
        "onnx/model.onnx",
        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
}
C_VALUES = (0.3, 1.0, 3.0, 10.0)


def checksum(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def stage_encoder(model_dir: Path, cache_dir: Path | None) -> None:
    for name, (remote_path, expected_sha) in ENCODER_FILES.items():
        destination = model_dir / name
        if cache_dir is None:
            url = f"https://huggingface.co/{ENCODER}/resolve/{REVISION}/{remote_path}?download=true"
            with urlopen(url, timeout=120) as response, destination.open("wb") as target:
                copyfileobj(response, target)
        else:
            copyfile(cache_dir / name, destination)
        if checksum(destination) != expected_sha:
            raise ValueError(f"{name} does not match the pinned MiniLM revision ({REVISION}).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--encoder-dir", type=Path, help="Reuse a directory with the verified encoder and tokenizer.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    train_csv = args.data_dir / "train.csv"
    validation_csv = args.data_dir / "validation.csv"
    train_reviews, train_labels = load_reviews(train_csv)
    validation_reviews, validation_labels = load_reviews(validation_csv)
    labels = sorted(set(train_labels))
    if set(validation_labels).difference(labels):
        raise ValueError("The validation split contains a label absent from training.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".minilm-", dir=args.output_dir) as temporary:
        staging = Path(temporary)
        stage_encoder(staging, args.encoder_dir)
        encoder = MiniLMEncoder(staging)
        print(f"Encoding {len(train_reviews)} training reviews.", flush=True)
        train_vectors = encoder.encode(train_reviews)
        print(f"Encoding {len(validation_reviews)} validation reviews.", flush=True)
        validation_vectors = encoder.encode(validation_reviews)

        trials = []
        best_f1 = -1.0
        for strength in C_VALUES:
            classifier = LogisticRegression(C=strength, class_weight="balanced", max_iter=1000)
            classifier.fit(train_vectors, train_labels)
            scores = evaluate(validation_labels, classifier.predict(validation_vectors), labels)
            trials.append({"C": strength, **scores})
            print(f"C={strength:g}: macro_f1={scores['macro_f1']:.4f}", flush=True)
            if scores["macro_f1"] > best_f1:
                best_f1 = scores["macro_f1"]
                selected = trials[-1]
                joblib.dump(classifier, staging / "classifier.joblib", compress=3)

        metrics = {
            "split": "validation",
            "encoder": ENCODER,
            "revision": REVISION,
            "encoder_frozen": True,
            "classifier": "class-weighted logistic regression",
            "max_tokens": MAX_TOKENS,
            "batch_size": BATCH_SIZE,
            "train_rows": len(train_reviews),
            "validation_rows": len(validation_reviews),
            "labels": labels,
            "selected": selected,
            "trials": trials,
            "sha256": {
                "train_csv": checksum(train_csv),
                "validation_csv": checksum(validation_csv),
                **{name: expected for name, (_, expected) in ENCODER_FILES.items()},
                "classifier.joblib": checksum(staging / "classifier.joblib"),
            },
        }
        (staging / "validation_metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        run_dir = staging.with_name(staging.name.replace(".minilm-", "run-", 1))
        staging.chmod(0o755)
        staging.rename(run_dir)

    print(f"Selected C={selected['C']:g} using validation Macro-F1.")
    print(f"Artifacts: {run_dir}")


if __name__ == "__main__":
    main()
