# App Review Classifier

IEMS5726 course project for finding bug reports and feature requests in app store reviews. The project compares TF-IDF with logistic regression and a small PyTorch LSTM on the same test split.

## Run the demo

Install the dependencies, prepare the dataset, and run the baseline training command below to produce the model checkpoint. Start the demo from the repository root.

```bash
python3 -m uvicorn application.app:app --host 127.0.0.1 --port 8000
```

The app loads `artifacts/baseline/model.joblib`. Set `REVIEW_CLASSIFIER_MODEL` to use a checkpoint stored elsewhere. [Open the local demo](http://127.0.0.1:8000)

Paste a single English review, or upload a UTF-8 CSV with a column named `review` and filter predictions by category. Extra columns are ignored. The app marks empty review rows and includes sample inputs for both modes.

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

The published workbook contains 3,691 rows. Cleaning removes 2 blank rows, 150 redundant same-label rows, and 728 rows from conflicting-label groups.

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

## Compare the trained models on the test split

```bash
python3 source_code/evaluate_models.py --lstm-model artifacts/lstm/run-xxxxxx/model.pt
```

Replace the example LSTM path with the saved checkpoint from the selected training run. The evaluator loads both saved classifiers and uses `test.csv` for the final comparison. It writes the metrics and input hashes, a predictions CSV keyed by review ID, and a side-by-side confusion matrix under `artifacts/evaluation/`. Each matrix uses true labels as rows and predicted labels as columns. Counts and percentages within each true class appear in the cells.

The demo default is TF-IDF with logistic regression, selected using validation Macro-F1.

## Data attribution

Assem Al-hawari (2019), *A dataset of Mobile application reviews for classifying reviews into software Engineering's maintenance tasks using data mining techniques*, version 2. We use the Maalej workbook from this release. The publisher lists the dataset under CC BY 4.0. [Mendeley Data](https://doi.org/10.17632/5fk732vkwr.2)
