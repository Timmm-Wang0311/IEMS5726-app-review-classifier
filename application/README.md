# Deploy the App Review Classifier

Extract the model archive into the project root. The archive contains MiniLM, TF-IDF and LSTM checkpoints. The submission ZIP provides its download link in `MODELS.md`.

## Run with Python 3.11

From the project root, install both runtime requirements files to enable all three models.

```bash
python3 -m pip install -r application/requirements.txt -r application/requirements-lstm.txt
python3 -m uvicorn application.app:app --host 127.0.0.1 --port 8000
```

[Open the local demo](http://127.0.0.1:8000/). The default is the MiniLM bundle at `artifacts/minilm` when it can be loaded. You can set `REVIEW_CLASSIFIER_MODEL` to a MiniLM directory or a TF-IDF checkpoint. The LSTM selector uses `REVIEW_CLASSIFIER_LSTM_MODEL` if set, then `artifacts/lstm/model.pt` if present, then the most recently modified checkpoint under `artifacts/lstm/run-*/model.pt`.

The server loads the default model at startup and loads the other checkpoints on first use. If a comparison model fails to load, the server logs the error and removes that choice from the menu. Restart after restoring its checkpoint or dependencies.

## Run with Docker

The image installs CPU inference dependencies and application code. Extract the model archive before starting the container, then mount its `artifacts` directory read-only.

```bash
docker build -t iems5726-review-classifier application
docker run --rm -p 127.0.0.1:8000:8000 \
  -e REVIEW_CLASSIFIER_MODEL=/app/artifacts/minilm \
  --mount "type=bind,source=$(pwd)/artifacts,target=/app/artifacts,readonly" \
  iems5726-review-classifier
```

For MiniLM alone, mount `artifacts/minilm` at `/models` and set `REVIEW_CLASSIFIER_MODEL=/models`. For TF-IDF alone, mount `artifacts/baseline/model.joblib` at `/models/model.joblib` and use the image's default model setting.

Choose a model in the **Model** menu. In **Single review**, paste an English review and click **Classify review**. In **CSV batch**, upload a UTF-8 CSV with a `review` column and click **Classify CSV**. Include `app` and `source_url` columns to show clickable review sources.

To reproduce the demo, upload [app_store_demo.csv](app_store_demo.csv) with MiniLM selected. It contains four short App Store review excerpts from Frotz, Ranker, Proton Drive, and mimi. Each row links to its original storefront's reviews page. Select **Bug report** in the Category menu to show the Frotz result.
