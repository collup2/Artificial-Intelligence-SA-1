"""
Run the full experiment from start to finish.

Usage:
    python -m src.main

The runner downloads the data if needed, runs the hold-out comparison and
cross-validation, writes the tables and figures, and prints a short summary.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .algorithms import HierarchicalDecisionList, WeightedScoringExpertSystem
from .config import (
    CLASS_ORDER,
    DATASET_DOI,
    DATA_PATH,
    FIGURE_DIR,
    METRICS_CSV_PATH,
    OUTPUT_DIR,
    PAPER_DIR,
    PREDICTIONS_PATH,
    RANDOM_STATE,
    RESULTS_PATH,
    RUN_LOG_PATH,
    SAMPLE_PATH,
    TABLE_DIR,
    TEST_SIZE,
    ensure_directories,
)
from .data_loader import (
    dataset_summary,
    download_dataset,
    load_dataset,
    save_stratified_sample,
)
from .evaluation import (
    cross_validation_experiment,
    holdout_experiment,
    save_metrics_csv,
    save_predictions,
    save_results,
)
from .visualisation import (
    plot_class_distribution,
    plot_confusion_matrices,
    plot_decision_flowchart,
    plot_per_class_f1,
    plot_performance_comparison,
    plot_score_distribution,
    plot_system_architecture,
)


def configure_logging() -> logging.Logger:
    """Log to both the console and ``outputs/run_log.txt``."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("car_rule_based")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(RUN_LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def write_tables(results: dict, frame: pd.DataFrame) -> None:
    """Save the nine paper tables as CSV files."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # Table 1: dataset attributes.
    attribute_rows = []
    for column in ["buying", "maint", "doors", "persons", "lug_boot", "safety"]:
        values = sorted(frame[column].unique().tolist())
        attribute_rows.append(
            {
                "attribute": column,
                "role": "input feature",
                "levels": len(values),
                "values": ", ".join(values),
            }
        )
    attribute_rows.append(
        {
            "attribute": "class",
            "role": "target",
            "levels": 4,
            "values": "unacc, acc, good, vgood",
        }
    )
    pd.DataFrame(attribute_rows).to_csv(
        TABLE_DIR / "table1_dataset_attributes.csv", index=False
    )

    # Table 2: class distribution.
    summary = results["dataset_summary"]
    pd.DataFrame(
        [
            {
                "class": label,
                "count": summary["class_counts"][label],
                "percentage": summary["class_percentages"][label],
            }
            for label in CLASS_ORDER
        ]
    ).to_csv(TABLE_DIR / "table2_class_distribution.csv", index=False)

    # Tables 3 and 4: rule inventories.
    pd.DataFrame(HierarchicalDecisionList().rules_for_table()).to_csv(
        TABLE_DIR / "table3_algorithm1_rules.csv", index=False
    )
    pd.DataFrame(WeightedScoringExpertSystem().rules_for_table()).to_csv(
        TABLE_DIR / "table4_algorithm2_rules.csv", index=False
    )

    # Table 5: hold-out headline metrics.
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
    pd.DataFrame(rows).to_csv(
        TABLE_DIR / "table5_holdout_metrics.csv", index=False
    )

    # Table 6: per-class metrics, long format.
    per_class_rows = []
    for algorithm, metrics in results["holdout"]["metrics"].items():
        for label in CLASS_ORDER:
            per_class_rows.append(
                {
                    "algorithm": algorithm,
                    "class": label,
                    **metrics["per_class"][label],
                }
            )
    pd.DataFrame(per_class_rows).to_csv(
        TABLE_DIR / "table6_per_class_metrics.csv", index=False
    )

    # Table 7: confusion matrices in long format.
    confusion_rows = []
    for algorithm, metrics in results["holdout"]["metrics"].items():
        for i, actual in enumerate(CLASS_ORDER):
            for j, predicted in enumerate(CLASS_ORDER):
                confusion_rows.append(
                    {
                        "algorithm": algorithm,
                        "actual": actual,
                        "predicted": predicted,
                        "count": metrics["confusion_matrix"][i][j],
                    }
                )
    pd.DataFrame(confusion_rows).to_csv(
        TABLE_DIR / "table7_confusion_matrices.csv", index=False
    )

    # Table 8: cross-validation folds.
    cv_rows = []
    for record in results["cross_validation"]["folds"]:
        cv_rows.append(
            {
                "fold": record["fold"],
                "threshold_unacc_acc": record["thresholds"][0],
                "threshold_acc_good": record["thresholds"][1],
                "threshold_good_vgood": record["thresholds"][2],
                "algorithm_1_accuracy": record["algorithm_1"]["accuracy"],
                "algorithm_1_f1_macro": record["algorithm_1"]["f1_macro"],
                "algorithm_2_accuracy": record["algorithm_2"]["accuracy"],
                "algorithm_2_f1_macro": record["algorithm_2"]["f1_macro"],
            }
        )
    pd.DataFrame(cv_rows).to_csv(
        TABLE_DIR / "table8_cross_validation.csv", index=False
    )

    # Table 9: McNemar contingency table.
    mcnemar = results["holdout"]["mcnemar"]
    pd.DataFrame(
        [
            {"outcome": "Both correct", "count": mcnemar["both_correct"]},
            {
                "outcome": "Algorithm 1 correct, Algorithm 2 wrong",
                "count": mcnemar["a_correct_b_wrong"],
            },
            {
                "outcome": "Algorithm 1 wrong, Algorithm 2 correct",
                "count": mcnemar["a_wrong_b_correct"],
            },
            {"outcome": "Both wrong", "count": mcnemar["both_wrong"]},
        ]
    ).to_csv(TABLE_DIR / "table9_mcnemar.csv", index=False)


def main() -> int:
    ensure_directories()
    logger = configure_logging()
    started = datetime.now(timezone.utc)

    logger.info("=" * 72)
    logger.info("CPU5006 rule-based car evaluation experiment")
    logger.info("Python %s | pandas %s | numpy %s", platform.python_version(), pd.__version__, np.__version__)
    logger.info("=" * 72)

    # Load and validate the dataset.
    logger.info("Acquiring dataset from %s", DATA_PATH)
    download_dataset(DATA_PATH)
    frame = load_dataset(DATA_PATH)
    summary = dataset_summary(frame)
    sample_path = save_stratified_sample(frame, SAMPLE_PATH)
    logger.info("Loaded %s records and %s features", summary["n_records"], summary["n_features"])
    logger.info("Class counts: %s", summary["class_counts"])
    logger.info("Stratified sample written to %s", sample_path)

    # Main hold-out comparison.
    logger.info("Running stratified 80/20 hold-out experiment ...")
    holdout = holdout_experiment(frame, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    thresholds = holdout["thresholds"]
    logger.info("Algorithm 2 calibrated thresholds: %s", thresholds)
    for algorithm, metrics in holdout["metrics"].items():
        logger.info(
            "%s | accuracy=%.4f | macro-F1=%.4f | weighted-F1=%.4f",
            algorithm,
            metrics["accuracy"],
            metrics["f1_macro"],
            metrics["f1_weighted"],
        )
    logger.info(
        "McNemar: statistic=%.4f, p=%.4g, discordant=%d",
        holdout["mcnemar"]["statistic"],
        holdout["mcnemar"]["p_value"],
        holdout["mcnemar"]["discordant_pairs"],
    )

    # Five-fold cross-validation.
    logger.info("Running 5-fold stratified cross-validation ...")
    cross_validation = cross_validation_experiment(frame)
    for algorithm, key in [
        ("Algorithm 1", "algorithm_1_summary"),
        ("Algorithm 2", "algorithm_2_summary"),
    ]:
        summary_cv = cross_validation[key]
        logger.info(
            "%s CV | accuracy=%.4f +/- %.4f | macro-F1=%.4f +/- %.4f",
            algorithm,
            summary_cv["accuracy"]["mean"],
            summary_cv["accuracy"]["std"],
            summary_cv["f1_macro"]["mean"],
            summary_cv["f1_macro"]["std"],
        )

    # Save the numbers, tables and predictions.
    results = {
        "metadata": {
            "title": "Hierarchical decision lists versus weighted scoring for rule-based car evaluation",
            "module": "CPU5006 Artificial Intelligence",
            "assessment": "S1 Rule-Based AI Scientific Research",
            "dataset": "Car Evaluation (UCI Machine Learning Repository)",
            "dataset_doi": DATASET_DOI,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_folds": 5,
            "run_started_utc": started.isoformat(),
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "dataset_summary": summary,
        "holdout": holdout,
        "cross_validation": cross_validation,
        "algorithm_1_rules": HierarchicalDecisionList().rules_for_table(),
        "algorithm_2_rules": WeightedScoringExpertSystem().rules_for_table(),
        "algorithm_2_threshold_grid": {
            "unacc_acc": [0, 30, 1],
            "acc_good": [40, 70, 1],
            "good_vgood": [75, 100, 1],
        },
    }

    predictions = holdout.pop("predictions")
    save_results(results, RESULTS_PATH)
    save_predictions(predictions, PREDICTIONS_PATH)
    save_metrics_csv(results, METRICS_CSV_PATH)
    write_tables(results, frame)
    logger.info("Results saved to %s", RESULTS_PATH)
    logger.info("Predictions saved to %s", PREDICTIONS_PATH)

    # Build the paper figures.
    logger.info("Generating figures ...")
    plot_system_architecture()
    plot_class_distribution(frame)
    plot_decision_flowchart()
    plot_score_distribution(predictions, thresholds)
    plot_performance_comparison(results)
    plot_per_class_f1(results)
    plot_confusion_matrices(results)
    logger.info("Figures written to %s", FIGURE_DIR)

    # Print a short summary for the terminal.
    print("\n" + "=" * 72)
    print("FINAL SUMMARY")
    print("=" * 72)
    print(f"Dataset: {summary['n_records']} records, {summary['n_features']} features")
    print(f"Hold-out: {holdout['test_size']} records (stratified 80/20 split)")
    print(f"Algorithm 2 thresholds: {thresholds}")
    for algorithm, metrics in holdout["metrics"].items():
        print(
            f"{algorithm:24s} accuracy={metrics['accuracy']:.3f} "
            f"macro-F1={metrics['f1_macro']:.3f} weighted-F1={metrics['f1_weighted']:.3f}"
        )
    print(
        f"McNemar p-value: {holdout['mcnemar']['p_value']:.4g} "
        f"(discordant pairs: {holdout['mcnemar']['discordant_pairs']})"
    )
    print(
        f"CV Algorithm 1: {cross_validation['algorithm_1_summary']['accuracy']['mean']:.3f} "
        f"+/- {cross_validation['algorithm_1_summary']['accuracy']['std']:.3f}"
    )
    print(
        f"CV Algorithm 2: {cross_validation['algorithm_2_summary']['accuracy']['mean']:.3f} "
        f"+/- {cross_validation['algorithm_2_summary']['accuracy']['std']:.3f}"
    )
    print("=" * 72)
    print(f"Paper builder: {PAPER_DIR / 'build_paper.py'}")
    print("=" * 72 + "\n")

    logger.info("Experiment completed in %.2f seconds", (datetime.now(timezone.utc) - started).total_seconds())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
