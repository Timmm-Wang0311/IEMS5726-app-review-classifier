"""Serve the app review classifier and its local demo."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import csv
from io import StringIO
import os
from pathlib import Path
import unicodedata

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
import joblib
from pydantic import BaseModel, Field


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = APP_DIR.parent / "artifacts" / "baseline" / "model.joblib"
DEFAULT_MINILM_MODEL = APP_DIR.parent / "artifacts" / "minilm"
MAX_REVIEW_LENGTH = 10_000
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 5_000
REVIEW_LABELS = {"bug_report", "feature_request", "user_experience", "rating"}


MODEL_NAMES = {"minilm": "MiniLM", "baseline": "TF-IDF + Logistic Regression", "lstm": "LSTM"}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    paths = {
        "minilm": DEFAULT_MINILM_MODEL,
        "baseline": DEFAULT_MODEL,
        "lstm": Path(os.getenv("REVIEW_CLASSIFIER_LSTM_MODEL", DEFAULT_MODEL.parents[1] / "lstm/model.pt")),
    }
    preferred = "minilm"
    if configured := os.getenv("REVIEW_CLASSIFIER_MODEL"):
        path = Path(configured)
        if not path.exists():
            raise RuntimeError(f"Configured checkpoint missing at {path}")
        preferred = "minilm" if path.is_dir() else "baseline"
        paths[preferred] = path

    models = {}
    for name, path in paths.items():
        if not path.exists():
            continue
        if name == "minilm":
            from application.minilm import MiniLMClassifier
            model = MiniLMClassifier(path)
        elif name == "lstm":
            from application.lstm_classifier import LSTMClassifier
            model = LSTMClassifier(path)
        else:
            model = joblib.load(path)
        if set(model.classes_) != REVIEW_LABELS:
            raise RuntimeError(f"{name} must predict the four project labels.")
        models[name] = model
    if not models:
        raise RuntimeError("No classifier weights found. Extract the model archive into the project root.")
    app.state.models = models
    app.state.default_model = preferred if preferred in models else next(iter(models))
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
    return {"default": request.app.state.default_model,
            "models": {key: MODEL_NAMES[key] for key in request.app.state.models}}


def select_model(request: Request, name: str | None):
    key = request.app.state.default_model if name is None else name
    if key not in request.app.state.models:
        raise HTTPException(422, "Selected model is unavailable.")
    return request.app.state.models[key]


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
