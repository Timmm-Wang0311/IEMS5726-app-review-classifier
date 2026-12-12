# App Review Classifier

IEMS5726 course project for finding bug reports and feature requests in app store reviews. The project compares TF-IDF with logistic regression, a small PyTorch LSTM trained from scratch, and frozen MiniLM embeddings with logistic regression on the same test split.

## Run the demo

Extract the model archive into the project root, or train a model using the commands below. Start the demo from the repository root.

```bash
python3 -m pip install -r application/requirements.txt -r application/requirements-lstm.txt
python3 -m uvicorn application.app:app --host 127.0.0.1 --port 8000
```

The app loads MiniLM from `artifacts/minilm` when that directory is present. A baseline-only checkout loads `artifacts/baseline/model.joblib`. Set `REVIEW_CLASSIFIER_MODEL` to choose a model bundle directory or a baseline checkpoint file. [Open the local demo](http://127.0.0.1:8000)

Use the **Model** menu for both single and CSV predictions. The menu uses the packaged LSTM at `artifacts/lstm/model.pt` or the latest local LSTM checkpoint. Set `REVIEW_CLASSIFIER_LSTM_MODEL` to choose a specific run.

Paste a single English review to classify it. For batch prediction, upload a UTF-8 CSV with a column named `review` and filter predictions by category. Optional `app` and `source_url` columns let readers trace each review to its source. The app marks empty review rows.

The application also has a runtime-only dependency file and a container configuration. [Deployment instructions](application/README.md)

## Prepare the dataset

```bash
python3 -m pip install -r requirements.txt
python3 source_code/prepare_data.py --download
```

The script fetches a pinned mirror of `Maalej Dataset.xlsx` and checks that its SHA-256 matches the publisher's file. To use a local copy, pass `--input "/path/to/Maalej Dataset.xlsx"`.

The script writes `reviews.csv`, `train.csv`, `validation.csv`, `test.csv`, and `summary.json` to `data/processed/`. The CSV columns are `review_id`, `review`, and `label`. The summary records the source checksum, cleaning counts, and class counts for every split. Raw and generated review data live in local, Git-ignored directories.

## Labels and split

| Source `task` | Model label |
| --- | --- |
| `PD` | `bug_report` |
| `FR` | `feature_request` |
| `UE` | `user_experience` |
| `RT` | `rating` |

The training input comes from the workbook's `review` column. The script normalizes Unicode and whitespace, then compares case-folded text to identify duplicates. For identical text with the same label it keeps one row. If the identical text has different labels, it excludes the whole group from the single-label experiment. Blank reviews are excluded too.

The split uses seed `5726` and shuffles within each label, targeting 70% training, 15% validation, and 15% testing. Build feature vocabularies and fit any data-dependent preprocessing on the training split. Use the validation split for model choices and reserve the test split for the final comparison.

The published workbook contains 3,691 rows. Cleaning removes 2 blank rows, 150 redundant same-label rows, and 728 rows across 353 groups of identical normalized text with different labels. The resulting single-label dataset contains 2,811 reviews.

| Label | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| `bug_report` | 230 | 49 | 49 |
| `feature_request` | 143 | 30 | 30 |
| `user_experience` | 219 | 47 | 47 |
| `rating` | 1,377 | 295 | 295 |
| **Total** | **1,969** | **421** | **421** |

## Train the text classification baseline

```bash
python3 source_code/train_baseline.py
```

The script fits TF-IDF and class-weighted logistic regression on `train.csv`. It compares validation predictions alongside a majority-class predictor and saves the fitted pipeline and metrics in `artifacts/baseline/`. The metrics include accuracy, Macro-F1, per-class precision and recall, and confusion matrices. Matrix rows are true labels and columns are predicted labels in the recorded label order.

## Train the LSTM

```bash
python3 source_code/train_lstm.py
```

The PyTorch model uses a word embedding, one LSTM layer, and a linear classifier. The vocabulary and class weights come from `train.csv`. Each review is capped at 96 tokens. The classifier reads the LSTM output at the last real token, so padding does not affect the selected representation.

Training runs on CPU with seed `5726` for up to 20 epochs. It evaluates the same `validation.csv` as the baseline and stops after five consecutive epochs without an improvement in validation Macro-F1. Each run has its own directory under `artifacts/lstm/` with `model.pt` for the best checkpoint and its vocabulary, `training_history.csv` for per-epoch metrics, and `validation_metrics.json` for the selected checkpoint's scores and confusion matrix.

## Train the MiniLM classifier

```bash
python3 -m source_code.train_minilm
```

The script downloads and verifies a pinned ONNX export and tokenizer for `sentence-transformers/all-MiniLM-L6-v2`. To reuse the files from an extracted weight bundle, pass `--encoder-dir artifacts/minilm`. The encoder produces 384-dimensional embeddings with attention-mask mean pooling and L2 normalization. It stays frozen while the class-weighted logistic regression head trains on `train.csv`. The script selects `C` from `0.3`, `1`, `3`, and `10` using validation Macro-F1. [Upstream model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

Each run writes the three runtime files and `validation_metrics.json` to `artifacts/minilm-training/run-*`. Pass the printed run directory as `REVIEW_CLASSIFIER_MODEL` to try it locally.

## Compare the trained models on the test split

```bash
python3 source_code/evaluate_models.py \
  --lstm-model artifacts/lstm/run-xxxxxx/model.pt \
  --minilm-model artifacts/minilm-training/run-xxxxxx
```

Use the saved checkpoint paths from training or `artifacts/lstm/model.pt` and `artifacts/minilm` from the extracted weights archive. The evaluator writes test metrics and input hashes, a predictions CSV keyed by review ID, and side-by-side confusion matrices to `artifacts/evaluation/`. Each matrix uses true labels as rows and predicted labels as columns. Counts and percentages within each true class appear in the cells.

MiniLM has the highest test Macro-F1 and bug report recall on the fixed split. With a MiniLM checkpoint, the evaluator also saves a paired 95% bootstrap interval for the Macro-F1 difference from TF-IDF. It resamples reviews within each true class and keeps the two models' predictions paired. [Full test comparison](SPEC.md#数据和模型)

## Generate report figures

```bash
python3 source_code/plot_report_figures.py \
  --lstm-history artifacts/lstm/run-xxxxxx/training_history.csv
```

Use the history from the LSTM run selected for the comparison. The script reads the counts from `data/processed/summary.json` and saves `review_class_distribution.png` and `lstm_learning_curves.png` to `artifacts/report/`. It plots the recorded weighted training and validation losses, validation Macro-F1 and accuracy, and the selected epoch. The test evaluator generates the third figure, `test_confusion_matrices.png`.

## Build the submission source ZIP

Extract the three-model weights into the project root before rebuilding. Pass the verified download URL with `--weights-url` so the submission archive includes it.

```bash
python3 source_code/build_delivery.py \
  --lstm-model artifacts/lstm/model.pt \
  --minilm-model artifacts/minilm \
  --weights-url 'https://drive.google.com/file/d/1BY0gbFdWpDtMEZrlvTnnEuNmUxRx9qWs/view'
```

The command creates `IEMS5726_App_Review_Classifier_Source.zip` and a separate model weights ZIP under `artifacts/delivery/`. The source ZIP contains the model link in `application/MODELS.md` and the demo CSV in `application/app_store_demo.csv`. If checkpoints change, upload the matching weights archive and use its download URL. The MiniLM encoder and tokenizer are distributed under Apache 2.0, with the license included in the model archive. [Apache License 2.0](source_code/licenses/MiniLM-Apache-2.0.txt)

## Data attribution

Assem Al-hawari (2019), *A dataset of Mobile application reviews for classifying reviews into software Engineering's maintenance tasks using data mining techniques*, version 2. We use the Maalej workbook from this release. The publisher lists the dataset under CC BY 4.0. [Mendeley Data](https://doi.org/10.17632/5fk732vkwr.2)
