"""Serve the app review classifier and its local demo."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import csv
from io import StringIO
import logging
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


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configured_model = os.environ.get("REVIEW_CLASSIFIER_MODEL")
    if configured_model is not None:
        model_path = Path(configured_model)
    else:
        model_path = DEFAULT_MINILM_MODEL if DEFAULT_MINILM_MODEL.is_dir() else DEFAULT_MODEL

    if model_path.is_dir():
        from application.minilm import MiniLMClassifier

        classifier = MiniLMClassifier(model_path)
    elif model_path.is_file():
        classifier = joblib.load(model_path)
    else:
        raise RuntimeError(
            f"Model checkpoint missing at {model_path}. Extract the model archive or run "
            "source_code/train_baseline.py, then check REVIEW_CLASSIFIER_MODEL."
        )
    if set(getattr(classifier, "classes_", ())) != REVIEW_LABELS:
        raise RuntimeError("The checkpoint must predict the four project labels.")
    app.state.classifier = classifier
    logging.getLogger("uvicorn.error").info("Loaded classifier from %s", model_path)
    yield


app = FastAPI(title="App Review Classifier", lifespan=lifespan)


class ReviewInput(BaseModel):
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


@app.post("/api/predict")
def predict(data: ReviewInput, request: Request) -> dict[str, str]:
    review = normalize_review(data.review)
    if not review:
        raise HTTPException(422, "Enter a review to classify.")
    if len(review) > MAX_REVIEW_LENGTH:
        raise HTTPException(422, "Keep the review within 10,000 characters.")
    label = request.app.state.classifier.predict([review])[0]
    return {"label": str(label)}


@app.post("/api/predict-batch", response_model_exclude_unset=True)
def predict_batch(file: UploadFile, request: Request) -> list[ClassifiedRow]:
    rows = read_csv_rows(file.file.read(MAX_CSV_BYTES + 1))
    non_empty = [row for row in rows if row.review]
    if non_empty:
        labels = request.app.state.classifier.predict([row.review for row in non_empty])
        for row, label in zip(non_empty, labels, strict=True):
            row.label = str(label)
    return rows
