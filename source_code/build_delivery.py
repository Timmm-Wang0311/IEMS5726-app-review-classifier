"""Build separate course source and model weight archives."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "artifacts" / "delivery"
BASELINE_MEMBER = "artifacts/baseline/model.joblib"
LSTM_MEMBER = "artifacts/lstm/model.pt"
MINILM_DIR = "artifacts/minilm"
MINILM_FILES = ("classifier.joblib", "model.onnx", "tokenizer.json")
MINILM_LICENSE = "source_code/licenses/MiniLM-Apache-2.0.txt"
WEIGHTS_NAME = "IEMS5726_App_Review_Classifier_Model_Weights.zip"
SOURCE_NAME = "IEMS5726_App_Review_Classifier_Source.zip"
SOURCE_DRAFT_NAME = "IEMS5726_App_Review_Classifier_Source_Draft.zip"
SOURCE_FILES = (
    "README.md",
    "SPEC.md",
    "requirements.txt",
    "source_code/build_delivery.py",
    "source_code/evaluate_models.py",
    "source_code/plot_report_figures.py",
    "source_code/prepare_data.py",
    "source_code/train_baseline.py",
    "source_code/train_lstm.py",
    "source_code/train_minilm.py",
    MINILM_LICENSE,
    "application/.dockerignore",
    "application/Dockerfile",
    "application/README.md",
    "application/app.py",
    "application/app_store_demo.csv",
    "application/index.html",
    "application/minilm.py",
    "application/lstm_classifier.py",
    "application/lstm_model.py",
    "application/requirements.txt",
    "application/requirements-lstm.txt",
)


def write_zip(path: Path, members: dict[str, bytes]) -> None:
    with ZipFile(path, "w") as archive:
        for name, content in sorted(members.items()):
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content)


def model_instructions(weights_url: str | None, archive_digest: str, has_minilm: bool) -> bytes:
    download = (
        f"[Download the trained model weights](<{weights_url}>)."
        if weights_url
        else f"Use the separate local archive `{WEIGHTS_NAME}` to try this draft. "
        "Provide its hosted download link when building the submission ZIP."
    )
    default = MINILM_DIR if has_minilm else BASELINE_MEMBER
    minilm = (
        f"- Frozen MiniLM ONNX encoder, tokenizer, and logistic regression head at `{MINILM_DIR}`. "
        "The original encoder and tokenizer are distributed under Apache 2.0. "
        "[Upstream model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)\n"
        if has_minilm
        else ""
    )
    return (
        "# Trained models\n\n"
        f"{download}\n\n"
        "Extract the weight archive into the project root. "
        f"The default application model from this archive is `{default}`. "
        "The model menu is available in both review modes. Install the LSTM dependencies to enable PyTorch inference.\n\n"
        f"- TF-IDF with logistic regression at `{BASELINE_MEMBER}`.\n"
        f"- PyTorch LSTM at `{LSTM_MEMBER}`.\n"
        f"{minilm}\n"
        f"Weight archive SHA-256 `{archive_digest}`. See `MODEL_WEIGHTS.json` in the "
        "weight archive for the individual checkpoint hashes. [Deployment instructions](README.md)\n"
    ).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-model", type=Path, default=ROOT / BASELINE_MEMBER)
    parser.add_argument("--lstm-model", type=Path, required=True)
    parser.add_argument("--minilm-model", type=Path, help="Include the MiniLM model directory in the weights ZIP.")
    parser.add_argument("--weights-url", help="Verified download link for the separate weight archive.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.weights_url:
        link = urlsplit(args.weights_url)
        if link.scheme != "https" or not link.hostname:
            parser.error("--weights-url must be an HTTPS link.")

    checkpoints = {
        BASELINE_MEMBER: args.baseline_model.read_bytes(),
        LSTM_MEMBER: args.lstm_model.read_bytes(),
    }
    has_minilm = args.minilm_model is not None
    if has_minilm:
        checkpoints.update({
            f"{MINILM_DIR}/{name}": (args.minilm_model / name).read_bytes()
            for name in MINILM_FILES
        })
        checkpoints[f"{MINILM_DIR}/LICENSE.txt"] = (ROOT / MINILM_LICENSE).read_bytes()

    manifest = {
        "training_dataset": "https://doi.org/10.17632/5fk732vkwr.2",
        "default_application_model": MINILM_DIR if has_minilm else BASELINE_MEMBER,
        "sha256": {name: sha256(content).hexdigest() for name, content in checkpoints.items()},
    }
    sources = {name: (ROOT / name).read_bytes() for name in SOURCE_FILES}
    source_name = SOURCE_NAME if args.weights_url else SOURCE_DRAFT_NAME

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".delivery-", dir=args.output_dir) as staging:
        stage = Path(staging)
        weights_path = stage / WEIGHTS_NAME
        write_zip(
            weights_path,
            {**checkpoints, "MODEL_WEIGHTS.json": (json.dumps(manifest, indent=2) + "\n").encode()},
        )
        with weights_path.open("rb") as archive:
            archive_digest = file_digest(archive, "sha256").hexdigest()
        sources["application/MODELS.md"] = model_instructions(args.weights_url, archive_digest, has_minilm)
        write_zip(stage / source_name, sources)

        output = args.output_dir / archive_digest[:12]
        output.mkdir(exist_ok=True)
        weights_path.replace(output / WEIGHTS_NAME)
        (stage / source_name).replace(output / source_name)

    print(f"Source archive: {output / source_name}")
    print(f"Weight archive: {output / WEIGHTS_NAME}")
    print(f"Weight archive SHA-256: {archive_digest}")


if __name__ == "__main__":
    main()
