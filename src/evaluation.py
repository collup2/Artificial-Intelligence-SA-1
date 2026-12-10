"""
Evaluation code for the hold-out and cross-validation experiments.

Includes the metrics used in the paper, McNemar's test, and helpers for
saving results and predictions.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from .algorithms import HierarchicalDecisionList, WeightedScoringExpertSystem
from .config import (
    CLASS_ORDER,
    CV_FOLDS,
    PREDICTIONS_PATH,
    RANDOM_STATE,
    RESULTS_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = CLASS_ORDER,
) -> dict:
    """Calculate overall and per-class metrics for one set of predictions."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(labels)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(macro[0]),
        "recall_macro": float(macro[1]),
        "f1_macro": float(macro[2]),
        "precision_weighted": float(weighted[0]),
        "recall_weighted": float(weighted[1]),
        "f1_weighted": float(weighted[2]),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": matrix.astype(int).tolist(),
        "n_samples": int(len(y_true)),
    }


def summarise_folds(fold_metrics: list[dict]) -> dict:
    """Return mean and sample standard deviation across folds."""
    keys = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "cohen_kappa",
    ]
    summary = {}
    for key in keys:
        values = np.array([fold[key] for fold in fold_metrics], dtype=float)
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "values": values.tolist(),
        }
    return summary


# ---------------------------------------------------------------------------
# McNemar's test
# ---------------------------------------------------------------------------
def mcnemar_test(
    y_true: Sequence[str],
    predictions_a: Sequence[str],
    predictions_b: Sequence[str],
) -> dict:
    """
    Two-sided McNemar test with continuity correction.

    The exact binomial p-value is used when the number of discordant pairs is
    small (<= 25); otherwise the chi-square approximation is reported. The
    exact p-value is computed with the standard library only.
    """
    y_true = np.asarray(y_true)
    correct_a = np.asarray(predictions_a) == y_true
    correct_b = np.asarray(predictions_b) == y_true

    both_correct = int(np.sum(correct_a & correct_b))
    a_correct_b_wrong = int(np.sum(correct_a & ~correct_b))
    a_wrong_b_correct = int(np.sum(~correct_a & correct_b))
    both_wrong = int(np.sum(~correct_a & ~correct_b))
    discordant = a_correct_b_wrong + a_wrong_b_correct

    if discordant == 0:
        statistic = 0.0
        p_value = 1.0
    else:
        statistic = (
            (abs(a_correct_b_wrong - a_wrong_b_correct) - 1) ** 2 / discordant
        )
        # For one degree of freedom, the chi-square survival function is
        # erfc(sqrt(statistic / 2)).
        p_value = math.erfc(math.sqrt(statistic / 2.0))

    exact_p = None
    if 0 < discordant <= 25:
        tail = sum(
            math.comb(discordant, k) for k in range(0, min(
                a_correct_b_wrong, a_wrong_b_correct
            ) + 1)
        ) / (2 ** discordant)
        exact_p = min(1.0, 2.0 * tail)

    return {
        "both_correct": both_correct,
        "a_correct_b_wrong": a_correct_b_wrong,
        "a_wrong_b_correct": a_wrong_b_correct,
        "both_wrong": both_wrong,
        "discordant_pairs": discordant,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "exact_p_value": exact_p,
        "significant_at_0_05": bool((exact_p if exact_p is not None else p_value) < 0.05),
    }


# ---------------------------------------------------------------------------
# Experiment runs
# ---------------------------------------------------------------------------
def holdout_experiment(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Run the primary 80/20 stratified hold-out comparison.

    Algorithm 2 thresholds are calibrated on the training partition only.
    """
    train, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        stratify=frame[TARGET_COLUMN],
    )

    hdl = HierarchicalDecisionList()
    wses = WeightedScoringExpertSystem()
    thresholds = wses.calibrate_thresholds(train)

    predictions = {
        "Algorithm 1 (HDL)": hdl.predict(test),
        "Algorithm 2 (WSES)": wses.predict(test),
    }
    y_true = test[TARGET_COLUMN].to_numpy()

    metrics = {
        name: compute_metrics(y_true, pred)
        for name, pred in predictions.items()
    }

    # Record which rules fired and how scores are distributed by class.
    fired = [
        hdl.explain(row)["rule_id"] for _, row in test.iterrows()
    ]
    rule_usage = dict(Counter(fired))
    scores = wses.score(test)
    score_by_class = {}
    for label in CLASS_ORDER:
        values = scores[y_true == label]
        if len(values):
            score_by_class[label] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "min": float(values.min()),
                "max": float(values.max()),
            }

    predicted_frame = test.copy()
    predicted_frame["pred_algorithm_1"] = predictions["Algorithm 1 (HDL)"]
    predicted_frame["pred_algorithm_2"] = predictions["Algorithm 2 (WSES)"]
    predicted_frame["score_algorithm_2"] = scores

    return {
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "thresholds": list(thresholds),
        "metrics": metrics,
        "mcnemar": mcnemar_test(
            y_true,
            predictions["Algorithm 1 (HDL)"],
            predictions["Algorithm 2 (WSES)"],
        ),
        "rule_usage_algorithm_1": rule_usage,
        "score_by_class_algorithm_2": score_by_class,
        "predictions": predicted_frame,
    }


def cross_validation_experiment(
    frame: pd.DataFrame,
    folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Stratified k-fold cross-validation.

    Algorithm 2 thresholds are re-calibrated inside every training fold, so
    the validation fold is never used for tuning. Algorithm 1 has no learned
    parameters and is applied unchanged.
    """
    splitter = StratifiedKFold(
        n_splits=folds, shuffle=True, random_state=random_state
    )
    fold_records = []

    for fold_index, (train_index, validation_index) in enumerate(
        splitter.split(frame, frame[TARGET_COLUMN]), start=1
    ):
        train = frame.iloc[train_index]
        validation = frame.iloc[validation_index]

        hdl = HierarchicalDecisionList()
        wses = WeightedScoringExpertSystem()
        thresholds = wses.calibrate_thresholds(train)

        y_true = validation[TARGET_COLUMN].to_numpy()
        pred_hdl = hdl.predict(validation)
        pred_wses = wses.predict(validation)

        fold_records.append(
            {
                "fold": fold_index,
                "thresholds": list(thresholds),
                "algorithm_1": compute_metrics(y_true, pred_hdl),
                "algorithm_2": compute_metrics(y_true, pred_wses),
            }
        )

    return {
        "folds": fold_records,
        "algorithm_1_summary": summarise_folds(
            [record["algorithm_1"] for record in fold_records]
        ),
        "algorithm_2_summary": summarise_folds(
            [record["algorithm_2"] for record in fold_records]
        ),
        "thresholds_by_fold": [record["thresholds"] for record in fold_records],
    }


# ---------------------------------------------------------------------------
# Saving results
# ---------------------------------------------------------------------------
def _to_builtin(value):
    """Recursively convert numpy / pandas objects into JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def save_results(results: dict, path: Path = RESULTS_PATH) -> Path:
    """Write the experiment results as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_to_builtin(results), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def save_predictions(frame: pd.DataFrame, path: Path = PREDICTIONS_PATH) -> Path:
    """Save all hold-out predictions for auditability."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def save_metrics_csv(results: dict, path: Path) -> Path:
    """Save the headline comparison as a small CSV."""
    rows = []
    for algorithm, metrics in results["holdout"]["metrics"].items():
        rows.append(
            {
                "algorithm": algorithm,
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "f1_weighted": metrics["f1_weighted"],
                "cohen_kappa": metrics["cohen_kappa"],
                "mcc": metrics["mcc"],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
