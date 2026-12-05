"""Evaluation against ground-truth sample_key.csv (2-column or 3-column formats)."""

from __future__ import annotations

import csv
from pathlib import Path

from .models import EvaluationResult
from .schema import InputDataError

POSITIVE_LABELS = frozenset({"1", "true", "yes", "y", "match", "positive"})
NEGATIVE_LABELS = frozenset({"0", "false", "no", "n", "non_match", "nomatch", "negative"})


def load_predictions_csv(matches_path: str | Path) -> set[tuple[str, str]]:
    """Load 2-column headerless matches.csv into a set of (id_a, id_b) tuples."""
    path = Path(matches_path)
    if not path.exists():
        raise InputDataError(f"Predictions file not found: {path}")

    pairs: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for line_num, row in enumerate(reader, start=1):
            if not row:
                continue
            if len(row) != 2:
                raise InputDataError(
                    f"Expected exactly 2 columns in {path} line {line_num}, got {len(row)}: {row}"
                )
            id_a, id_b = row[0].strip(), row[1].strip()
            if not id_a or not id_b:
                raise InputDataError(f"Empty ID in {path} line {line_num}")
            pairs.add((id_a, id_b))
    return pairs


def _looks_like_header(row: list[str]) -> bool:
    joined = " ".join(c.strip().lower() for c in row)
    header_hints = ("id_a", "id_b", "record_id", "register_a", "register_b", "label", "match")
    return any(h in joined for h in header_hints)


def load_sample_key(sample_key_path: str | Path) -> tuple[str, set[tuple[str, str]], set[tuple[str, str]]]:
    """
    Load sample_key.csv.
    Returns (mode, positive_pairs, negative_pairs):
      - mode == "labeled_pairs": 3-column (id_a, id_b, label) with explicit positives & negatives
      - mode == "positive_key": 2-column (id_a, id_b) representing ground-truth matches
    """
    path = Path(sample_key_path)
    if not path.exists():
        raise InputDataError(f"Sample key file not found: {path}")
    if path.stat().st_size == 0:
        raise InputDataError(f"Sample key file is empty: {path}")

    positives: set[tuple[str, str]] = set()
    negatives: set[tuple[str, str]] = set()
    has_three_cols = False

    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        rows = [r for r in reader if r and any(c.strip() for c in r)]

    if not rows:
        raise InputDataError(f"Sample key file has no rows: {path}")

    start_idx = 1 if _looks_like_header(rows[0]) else 0
    for idx, row in enumerate(rows[start_idx:], start=start_idx + 1):
        if len(row) == 2:
            id_a, id_b = row[0].strip(), row[1].strip()
            if id_a and id_b:
                positives.add((id_a, id_b))
        elif len(row) >= 3:
            has_three_cols = True
            id_a, id_b = row[0].strip(), row[1].strip()
            lbl = row[2].strip().lower()
            if not id_a or not id_b:
                continue
            if lbl in POSITIVE_LABELS:
                positives.add((id_a, id_b))
            elif lbl in NEGATIVE_LABELS:
                negatives.add((id_a, id_b))
            else:
                raise InputDataError(
                    f"Unrecognized label {row[2]!r} at line {idx} of {path}"
                )
        else:
            raise InputDataError(f"Malformed row at line {idx} of {path}: {row}")

    mode = "labeled_pairs" if has_three_cols else "positive_key"
    return mode, positives, negatives


def evaluate_predictions(
    predicted_pairs: set[tuple[str, str]],
    sample_key_path: str | Path,
    score_lookup: dict[tuple[str, str], float] | None = None,
) -> EvaluationResult:
    """Compute TP, FP, FN, TN, Precision, Recall, and F1 against sample_key.csv."""
    mode, positives, negatives = load_sample_key(sample_key_path)
    score_lookup = score_lookup or {}

    if mode == "labeled_pairs":
        tp_set = predicted_pairs & positives
        fp_set = predicted_pairs & negatives
        fn_set = positives - predicted_pairs
        tn_set = negatives - predicted_pairs
        tp = len(tp_set)
        fp = len(fp_set)
        fn = len(fn_set)
        tn = len(tn_set)
        evaluated_preds = tp + fp
    else:
        # 2-column ground truth: scope evaluation to IDs covered by sample_key
        sample_ids_a = {a for a, _ in positives}
        sample_ids_b = {b for _, b in positives}
        scoped_preds = {
            pair for pair in predicted_pairs if pair[0] in sample_ids_a or pair[1] in sample_ids_b
        }
        tp_set = scoped_preds & positives
        fp_set = scoped_preds - positives
        fn_set = positives - scoped_preds
        tp = len(tp_set)
        fp = len(fp_set)
        fn = len(fn_set)
        tn = 0
        evaluated_preds = len(scoped_preds)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    fp_examples = sorted(
        [(a, b, score_lookup.get((a, b), 0.0)) for a, b in fp_set],
        key=lambda x: (-x[2], x[0], x[1]),
    )[:15]
    fn_examples = sorted(fn_set)[:15]

    return EvaluationResult(
        mode=mode,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
        ground_truth_positives=len(positives),
        evaluated_predictions=evaluated_preds,
        total_predictions=len(predicted_pairs),
        sample_fp_examples=fp_examples,
        sample_fn_examples=fn_examples,
    )
