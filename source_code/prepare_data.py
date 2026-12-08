"""Prepare reproducible, single-label splits from the Maalej workbook."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from typing import NamedTuple
import unicodedata
from urllib.request import urlopen

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
WORKBOOK_NAME = "Maalej Dataset.xlsx"
DEFAULT_INPUT = ROOT / "data" / "raw" / WORKBOOK_NAME
DEFAULT_OUTPUT = ROOT / "data" / "processed"
DATASET_PAGE = "https://data.mendeley.com/datasets/5fk732vkwr/2"
WORKBOOK_SHA256 = "df9ab4acb5d943b7feeac4a0438d0251282855744911bf0dd2b9b37c7a8a2402"
MIRROR_URL = (
    "https://raw.githubusercontent.com/mohammadzaeem/classification_of_app_reviews/"
    "40582a810f67ef86a7c7d59458338b0cc1e812f1/"
    "data/original%20datasets/Maalej%20Dataset.xlsx"
)
LABEL_MAP = {
    "PD": "bug_report",
    "FR": "feature_request",
    "UE": "user_experience",
    "RT": "rating",
}
LABELS = tuple(LABEL_MAP.values())
SEED = 5726
HOLDOUT_FRACTION = 0.15


class Review(NamedTuple):
    review_id: int
    review: str
    label: str


def download_workbook(destination: Path) -> None:
    with urlopen(MIRROR_URL, timeout=40) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != WORKBOOK_SHA256:
        raise ValueError("The downloaded workbook does not match Maalej version 2.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)


def clean_reviews(workbook_path: Path) -> tuple[list[Review], dict]:
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    raw_counts = Counter()
    blank_counts = Counter()
    by_text = defaultdict(list)

    try:
        rows = workbook["Sheet 1"].iter_rows(values_only=True)
        header = next(rows)
        id_column = header.index("id_num")
        review_column = header.index("review")
        label_column = header.index("task")

        for row in rows:
            label = LABEL_MAP[row[label_column]]
            raw_counts[label] += 1
            raw_review = row[review_column] or ""
            review = " ".join(unicodedata.normalize("NFKC", raw_review).split())
            if not review:
                blank_counts[label] += 1
                continue

            by_text[review.casefold()].append(Review(row[id_column], review, label))
    finally:
        workbook.close()

    kept = []
    duplicate_counts = Counter()
    conflict_counts = Counter()
    conflict_groups = 0
    for group in by_text.values():
        if len({item.label for item in group}) > 1:
            conflict_groups += 1
            conflict_counts.update(item.label for item in group)
            continue

        first = group[0]
        kept.append(first)
        duplicate_counts[first.label] += len(group) - 1

    kept.sort(key=lambda item: item.review_id)
    cleaning = {
        "raw_rows": sum(raw_counts.values()),
        "raw_by_label": {label: raw_counts[label] for label in LABELS},
        "blank_rows_removed": sum(blank_counts.values()),
        "same_label_duplicates_removed": sum(duplicate_counts.values()),
        "conflicting_text_groups": conflict_groups,
        "conflicting_rows_removed": sum(conflict_counts.values()),
        "conflicting_rows_by_label": {label: conflict_counts[label] for label in LABELS},
        "clean_rows": len(kept),
    }
    return kept, cleaning


def split_reviews(reviews: list[Review]) -> dict[str, list[Review]]:
    by_label = defaultdict(list)
    for review in reviews:
        by_label[review.label].append(review)

    rng = random.Random(SEED)
    splits = {"train": [], "validation": [], "test": []}
    for label in LABELS:
        group = by_label[label]
        holdout_size = round(HOLDOUT_FRACTION * len(group))
        if holdout_size == 0 or 2 * holdout_size >= len(group):
            raise ValueError(f"The {label} class has too few reviews for three splits.")

        rng.shuffle(group)
        splits["validation"].extend(group[:holdout_size])
        splits["test"].extend(group[holdout_size : 2 * holdout_size])
        splits["train"].extend(group[2 * holdout_size :])

    for split in splits.values():
        split.sort(key=lambda item: item.review_id)
    return splits


def write_outputs(output_dir: Path, reviews: list[Review], splits: dict, cleaning: dict) -> None:
    tables = {"reviews": reviews, **splits}
    distribution = {}
    for name, rows in tables.items():
        counts = Counter(row.label for row in rows)
        distribution[name] = {
            "rows": len(rows),
            "by_label": {label: counts[label] for label in LABELS},
        }

    summary = {
        "source": {
            "publication": DATASET_PAGE,
            "doi": "10.17632/5fk732vkwr.2",
            "workbook_sha256": WORKBOOK_SHA256,
            "verified_mirror": MIRROR_URL,
        },
        "cleaning": cleaning,
        "seed": SEED,
        "target_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "tables": distribution,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output_dir) as temporary:
        staging = Path(temporary)
        for name, rows in tables.items():
            with (staging / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(Review._fields)
                writer.writerows(rows)

        summary_path = staging / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for name in tables:
            (staging / f"{name}.csv").replace(output_dir / f"{name}.csv")
        summary_path.replace(output_dir / summary_path.name)

    print(f"Prepared {len(reviews)} unique reviews in {output_dir}")
    for name, rows in splits.items():
        print(f"{name}: {len(rows)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--download", action="store_true", help="Fetch the verified workbook if missing.")
    args = parser.parse_args()

    if args.download and not args.input.exists():
        download_workbook(args.input)
    if not args.input.is_file():
        parser.error(f"Workbook not found at {args.input}. Run with --download or provide --input.")
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != WORKBOOK_SHA256:
        parser.error("The workbook differs from the published Maalej version 2 file.")

    reviews, cleaning = clean_reviews(args.input)
    write_outputs(args.output_dir, reviews, split_reviews(reviews), cleaning)


if __name__ == "__main__":
    main()
