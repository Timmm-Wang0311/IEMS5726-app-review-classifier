# Deploy the App Review Classifier

The application runs a frozen MiniLM encoder and a fitted logistic regression head on CPU. A TF-IDF checkpoint can also be loaded for the demo. The model selector offers each installed checkpoint for both single and CSV predictions, including LSTM at `artifacts/lstm/model.pt`.

Extract the model archive into the project root. The MiniLM bundle contains `artifacts/minilm/model.onnx`, `tokenizer.json`, and `classifier.joblib`. A submission ZIP includes its download link in `MODELS.md`.

## Run with Python 3.11

From the project root, install the runtime dependencies and start the service.

```bash
python3 -m pip install -r application/requirements.txt
python3 -m uvicorn application.app:app --host 127.0.0.1 --port 8000
```

Set `REVIEW_CLASSIFIER_MODEL` to use a trained MiniLM directory or an individual TF-IDF checkpoint. The latter defaults to `artifacts/baseline/model.joblib` when the MiniLM directory is absent. [Open the local demo](http://127.0.0.1:8000/)

## Run with Docker

From the project root, build the image and mount the extracted artifacts directory for all three models.

```bash
docker build -t iems5726-review-classifier application
docker run --rm -p 127.0.0.1:8000:8000 \
  -e REVIEW_CLASSIFIER_MODEL=/app/artifacts/minilm \
  --mount "type=bind,source=$(pwd)/artifacts,target=/app/artifacts,readonly" \
  iems5726-review-classifier
```

For the baseline, mount `artifacts/baseline/model.joblib` as `/models/model.joblib` and use the image's default model setting.

In **Single review**, paste an English review and click **Classify review**. In **CSV batch**, upload a UTF-8 CSV with a `review` column and click **Classify CSV**.

Include `app` and `source_url` columns to show the app name as a link to the review source in the results table.
