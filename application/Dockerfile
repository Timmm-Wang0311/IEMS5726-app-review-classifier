FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    REVIEW_CLASSIFIER_MODEL=/models/model.joblib

WORKDIR /app
COPY requirements.txt requirements-lstm.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu -r requirements-lstm.txt
COPY app.py index.html minilm.py lstm_classifier.py lstm_model.py ./application/

USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "application.app:app", "--host", "0.0.0.0", "--port", "8000"]
