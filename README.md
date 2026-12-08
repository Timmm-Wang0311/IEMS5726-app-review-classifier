# App Review Classifier

IEMS5726 course project. The application will help mobile app teams find bug reports and feature requests in a batch of store reviews. The planned comparison uses TF-IDF with logistic regression and a small PyTorch LSTM on the same test split.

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

## Data attribution

Assem Al-hawari (2019), *A dataset of Mobile application reviews for classifying reviews into software Engineering's maintenance tasks using data mining techniques*, version 2. We use the Maalej workbook from this release. The publisher lists the dataset under CC BY 4.0. [Mendeley Data](https://doi.org/10.17632/5fk732vkwr.2)
