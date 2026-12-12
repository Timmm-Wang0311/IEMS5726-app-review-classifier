"""Serve the app review classifier and its local demo."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import csv
from io import StringIO
import logging
import os
from pathlib import Path
from threading import Lock
import unicodedata

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
import joblib
from pydantic import BaseModel, Field


APP_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = APP_DIR.parent / "artifacts"
DEFAULT_MODEL = ARTIFACTS_DIR / "baseline" / "model.joblib"
DEFAULT_MINILM_MODEL = ARTIFACTS_DIR / "minilm"
DEFAULT_LSTM_DIR = ARTIFACTS_DIR / "lstm"
MINILM_FILES = ("classifier.joblib", "tokenizer.json", "model.onnx")
LOGGER = logging.getLogger("uvicorn.error")
MAX_REVIEW_LENGTH = 10_000
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 5_000
REVIEW_LABELS = {"bug_report", "feature_request", "user_experience", "rating"}


MODEL_NAMES = {
    "minilm": "MiniLM",
    "baseline": "TF-IDF + Logistic Regression",
    "lstm": "LSTM",
}


def find_lstm_checkpoint() -> Path:
    if configured := os.environ.get("REVIEW_CLASSIFIER_LSTM_MODEL"):
        return Path(configured)

    packaged = DEFAULT_LSTM_DIR / "model.pt"
    if packaged.is_file():
        return packaged

    checkpoints = (
        path for path in DEFAULT_LSTM_DIR.glob("run-*/model.pt") if path.is_file()
    )
    return max(
        checkpoints, key=lambda path: (path.stat().st_mtime_ns, path.parent.name), default=packaged,
    )


def load_model(name: str, path: Path):
    if name == "minilm":
        from application.minilm import MiniLMClassifier

        model = MiniLMClassifier(path)
    elif name == "lstm":
        from application.lstm_classifier import LSTMClassifier

        model = LSTMClassifier(path)
    else:
        model = joblib.load(path)

    if set(getattr(model, "classes_", ())) != REVIEW_LABELS:
        raise RuntimeError(f"{MODEL_NAMES[name]} must predict the four project labels.")

    LOGGER.info("Loaded %s from %s", MODEL_NAMES[name], path)
    return model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    lstm_path = find_lstm_checkpoint()
    paths = {}
    if all((DEFAULT_MINILM_MODEL / file).is_file() for file in MINILM_FILES):
        paths["minilm"] = DEFAULT_MINILM_MODEL
    if DEFAULT_MODEL.is_file():
        paths["baseline"] = DEFAULT_MODEL
    if lstm_path.is_file():
        paths["lstm"] = lstm_path
    elif os.environ.get("REVIEW_CLASSIFIER_LSTM_MODEL"):
        LOGGER.warning("Configured LSTM checkpoint missing at %s", lstm_path)

    if configured := os.environ.get("REVIEW_CLASSIFIER_MODEL"):
        path = Path(configured)
        if not path.exists():
            raise RuntimeError(f"Configured checkpoint missing at {path}")
        default = "minilm" if path.is_dir() else "baseline"
        model = load_model(default, path)
        paths[default] = path
    else:
        for default, path in tuple(paths.items()):
            try:
                model = load_model(default, path)
                break
            except Exception:
                LOGGER.exception("Could not load %s from %s", MODEL_NAMES[default], path)
                del paths[default]
        else:
            raise RuntimeError(
                "No classifier could be loaded. Extract the model archive into the project root."
            )

    app.state.default_model = default
    app.state.models = {default: model}
    app.state.model_paths = paths
    app.state.model_lock = Lock()
    yield


app = FastAPI(title="App Review Classifier", lifespan=lifespan)


class ReviewInput(BaseModel):
    model: str | None = None
    review: str = Field(min_length=1, max_length=MAX_REVIEW_LENGTH)


class ClassifiedRow(BaseModel):
    row: int
    review: str
    label: str | None = None
    app: str | None = None
    source_url: str | None = None


def normalize_review(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def read_csv_rows(raw: bytes) -> list[ClassifiedRow]:
    if len(raw) > MAX_CSV_BYTES:
        raise HTTPException(413, "Choose a CSV file of 5 MB or less.")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise HTTPException(422, "Save the CSV file with UTF-8 encoding and try again.") from error

    rows = []
    try:
        reader = csv.DictReader(StringIO(content, newline=""), strict=True)
        if (reader.fieldnames or []).count("review") != 1:
            raise HTTPException(422, 'The CSV must have one column named "review".')
        for index, row in enumerate(reader, start=1):
            if index > MAX_CSV_ROWS:
                raise HTTPException(413, "Split the CSV into batches of up to 5,000 reviews.")
            if None in row or any(value is None for value in row.values()):
                raise HTTPException(422, f"Check the number of fields in review row {index}.")
            review = normalize_review(row["review"])
            if len(review) > MAX_REVIEW_LENGTH:
                raise HTTPException(422, f"Review row {index} exceeds 10,000 characters.")
            classified = ClassifiedRow(row=index, review=review, label=None)
            if app_name := row.get("app", "").strip():
                classified.app = app_name
            if source_url := row.get("source_url", "").strip():
                classified.source_url = source_url
            rows.append(classified)
    except csv.Error as error:
        raise HTTPException(422, "The CSV could not be read. Check the delimiters and quotes.") from error

    if not rows:
        raise HTTPException(422, "Add at least one review row below the CSV header.")
    return rows


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(APP_DIR / "index.html")


@app.get("/api/models")
def list_models(request: Request):
    state = request.app.state
    with state.model_lock:
        models = {key: MODEL_NAMES[key] for key in MODEL_NAMES if key in state.model_paths}
    return {"default": state.default_model, "models": models}


def select_model(request: Request, name: str | None):
    state = request.app.state
    key = state.default_model if name is None else name
    cached = state.models.get(key)
    if cached is not None:
        return cached

    with state.model_lock:
        if key in state.models:
            return state.models[key]
        if key not in state.model_paths:
            raise HTTPException(422, "Selected model is unavailable.")
        path = state.model_paths[key]
        try:
            model = load_model(key, path)
        except Exception as error:
            LOGGER.exception("Could not load %s from %s", MODEL_NAMES[key], path)
            del state.model_paths[key]
            raise HTTPException(
                503, f"{MODEL_NAMES[key]} could not be loaded. Try an available model."
            ) from error
        state.models[key] = model
        return model


@app.post("/api/predict")
def predict(data: ReviewInput, request: Request) -> dict[str, str]:
    review = normalize_review(data.review)
    if not review:
        raise HTTPException(422, "Enter a review to classify.")
    if len(review) > MAX_REVIEW_LENGTH:
        raise HTTPException(422, "Keep the review within 10,000 characters.")
    label = select_model(request, data.model).predict([review])[0]
    return {"label": str(label)}


@app.post("/api/predict-batch", response_model_exclude_unset=True)
def predict_batch(file: UploadFile, request: Request, model: str | None = None) -> list[ClassifiedRow]:
    classifier = select_model(request, model)
    rows = read_csv_rows(file.file.read(MAX_CSV_BYTES + 1))
    non_empty = [row for row in rows if row.review]
    if non_empty:
        labels = classifier.predict([row.review for row in non_empty])
        for row, label in zip(non_empty, labels, strict=True):
            row.label = str(label)
    return rows
