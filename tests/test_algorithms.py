"""
Tests for the rule-based classifiers and the evaluation code.

Run from the project root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.algorithms import (
    HierarchicalDecisionList,
    WeightedScoringExpertSystem,
    comfort_high,
    price_pair,
    soft_comfort,
)
from src.config import CLASS_ORDER
from src.data_loader import dataset_summary, load_dataset
from src.evaluation import compute_metrics, holdout_experiment, mcnemar_test


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_car(**overrides) -> pd.Series:
    """Return one symbolic car with sensible defaults for each test."""
    values = {
        "buying": "low",
        "maint": "low",
        "doors": "4",
        "persons": "4",
        "lug_boot": "big",
        "safety": "high",
    }
    values.update(overrides)
    return pd.Series(values)


def make_frame(*rows: pd.Series) -> pd.DataFrame:
    """Stack test cars into a DataFrame with a clean integer index."""
    return pd.DataFrame([row.to_dict() for row in rows])


class TestDomainHelpers(unittest.TestCase):
    def test_price_pair(self):
        frame = make_frame(
            make_car(buying="low", maint="med"),
            make_car(buying="vhigh", maint="high"),
        )
        pairs = price_pair(frame).tolist()
        self.assertEqual(pairs, [("low", "med"), ("vhigh", "high")])

    def test_high_comfort_definitions(self):
        frame = make_frame(
            make_car(lug_boot="big", doors="2", persons="2"),          # big boot
            make_car(lug_boot="med", doors="4", persons="4"),           # four doors
            make_car(lug_boot="med", doors="5more", persons="more"),    # five doors
            make_car(lug_boot="med", doors="3", persons="more"),        # three + capacity
            make_car(lug_boot="med", doors="3", persons="4"),           # three + four seats
            make_car(lug_boot="small", doors="4", persons="4"),         # small boot
        )
        self.assertEqual(
            comfort_high(frame).tolist(),
            [True, True, True, True, False, False],
        )

    def test_soft_comfort(self):
        frame = make_frame(
            make_car(lug_boot="med", doors="2", persons="4"),    # medium, not high
            make_car(lug_boot="small", doors="3", persons="4"),  # small, not two doors
            make_car(lug_boot="small", doors="2", persons="4"),  # small two-door
            make_car(lug_boot="big", doors="2", persons="4"),    # already high
        )
        self.assertEqual(
            soft_comfort(frame).tolist(),
            [True, True, False, False],
        )


class TestHierarchicalDecisionList(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = HierarchicalDecisionList()

    def test_rule_inventory(self):
        self.assertEqual(len(self.model.rules), 9)
        self.assertEqual(
            [rule.rule_id for rule in self.model.rules],
            [f"R{i}" for i in range(1, 10)],
        )

    def test_first_matching_rule_and_class(self):
        cases = [
            (make_car(safety="low"), "R1", "unacc"),
            (make_car(persons="2"), "R2", "unacc"),
            (
                make_car(doors="2", lug_boot="small", persons="more"),
                "R3",
                "unacc",
            ),
            (
                make_car(buying="vhigh", maint="vhigh"),
                "R4",
                "unacc",
            ),
            (
                make_car(buying="high", maint="vhigh"),
                "R5",
                "unacc",
            ),
            (
                make_car(
                    buying="low",
                    maint="low",
                    doors="4",
                    persons="4",
                    lug_boot="big",
                    safety="high",
                ),
                "R6",
                "vgood",
            ),
            (
                make_car(
                    buying="low",
                    maint="low",
                    doors="3",
                    persons="4",
                    lug_boot="small",
                    safety="high",
                ),
                "R7",
                "good",
            ),
            (
                make_car(
                    buying="low",
                    maint="low",
                    doors="4",
                    persons="4",
                    lug_boot="big",
                    safety="med",
                ),
                "R8",
                "good",
            ),
            (
                make_car(
                    buying="med",
                    maint="high",
                    doors="4",
                    persons="4",
                    lug_boot="big",
                    safety="med",
                ),
                "R9",
                "acc",
            ),
        ]
        for row, expected_rule, expected_class in cases:
            with self.subTest(rule=expected_rule):
                explanation = self.model.explain(row)
                self.assertEqual(explanation["rule_id"], expected_rule)
                self.assertEqual(explanation["conclusion"], expected_class)
                self.assertEqual(self.model.predict_one(row), expected_class)

    def test_safety_veto_cannot_be_compensated(self):
        unsafe_but_luxurious = make_car(
            buying="low",
            maint="low",
            doors="5more",
            persons="more",
            lug_boot="big",
            safety="low",
        )
        self.assertEqual(self.model.predict_one(unsafe_but_luxurious), "unacc")
        self.assertEqual(
            self.model.explain(unsafe_but_luxurious)["rule_id"], "R1"
        )

    def test_predict_returns_numpy_labels(self):
        frame = make_frame(
            make_car(safety="low"),
            make_car(buying="low", maint="low", safety="high"),
        )
        predictions = self.model.predict(frame)
        self.assertEqual(predictions.tolist(), ["unacc", "vgood"])


class TestWeightedScoringExpertSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = WeightedScoringExpertSystem()

    def test_rule_inventory(self):
        self.assertEqual(len(self.model.rules), 15)
        self.assertEqual(
            [rule.rule_id for rule in self.model.rules],
            [f"S{i}" for i in range(1, 16)],
        )

    def test_known_scores_and_classes(self):
        cases = [
            (make_car(safety="low"), -65.0, "unacc"),
            (make_car(persons="2"), 5.0, "unacc"),
            (
                make_car(doors="2", lug_boot="small", persons="more"),
                65.0,
                "good",
            ),
            (make_car(buying="vhigh", maint="vhigh"), 35.0, "acc"),
            (make_car(buying="high", maint="vhigh"), 35.0, "acc"),
            (
                make_car(
                    buying="low",
                    maint="low",
                    doors="4",
                    persons="4",
                    lug_boot="big",
                    safety="high",
                ),
                105.0,
                "vgood",
            ),
            (
                make_car(
                    buying="low",
                    maint="low",
                    doors="3",
                    persons="4",
                    lug_boot="small",
                    safety="high",
                ),
                65.0,
                "good",
            ),
            (
                make_car(
                    buying="low",
                    maint="low",
                    doors="4",
                    persons="4",
                    lug_boot="big",
                    safety="med",
                ),
                60.0,
                "good",
            ),
            (
                make_car(
                    buying="med",
                    maint="high",
                    doors="4",
                    persons="4",
                    lug_boot="big",
                    safety="med",
                ),
                25.0,
                "acc",
            ),
        ]
        for row, expected_score, expected_class in cases:
            with self.subTest(score=expected_score):
                frame = make_frame(row)
                self.assertAlmostEqual(
                    float(self.model.score(frame)[0]), expected_score
                )
                self.assertEqual(self.model.predict(frame)[0], expected_class)

    def test_threshold_mapping(self):
        scores = [14, 15, 54, 55, 84, 85, 110]
        expected = ["unacc", "acc", "acc", "good", "good", "vgood", "vgood"]
        self.assertEqual(
            self.model.predict_from_scores(scores).tolist(), expected
        )

    def test_thresholds_must_increase(self):
        with self.assertRaises(ValueError):
            WeightedScoringExpertSystem(thresholds=(15, 85, 55))
        with self.assertRaises(ValueError):
            WeightedScoringExpertSystem(thresholds=(15, 55))

    def test_explain_activates_expected_rules(self):
        explanation = self.model.explain(
            make_car(
                buying="low",
                maint="low",
                doors="4",
                persons="4",
                lug_boot="big",
                safety="high",
            )
        )
        self.assertEqual(explanation["score"], 105)
        self.assertEqual(explanation["prediction"], "vgood")
        activated = {rule["rule_id"] for rule in explanation["activated_rules"]}
        self.assertTrue({"S3", "S5", "S7", "S10", "S13"}.issubset(activated))

    def test_calibration_with_tiny_grid(self):
        frame = make_frame(
            make_car(safety="low"),
            make_car(persons="2"),
            make_car(
                buying="low",
                maint="low",
                lug_boot="big",
                safety="high",
            ),
            make_car(
                buying="med",
                maint="high",
                lug_boot="big",
                safety="med",
            ),
        )
        frame["class"] = ["unacc", "unacc", "vgood", "acc"]
        calibrated = self.model.calibrate_thresholds(
            frame,
            grid={
                "unacc_acc": range(15, 16),
                "acc_good": range(55, 56),
                "good_vgood": range(85, 86),
            },
        )
        self.assertEqual(calibrated, (15, 55, 85))


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = load_dataset()
        cls.summary = dataset_summary(cls.frame)

    def test_shape_and_columns(self):
        self.assertEqual(self.frame.shape, (1728, 7))
        self.assertEqual(self.summary["n_features"], 6)
        self.assertEqual(self.summary["n_classes"], 4)

    def test_no_missing_or_duplicate_rows(self):
        self.assertEqual(self.summary["missing_values"], 0)
        self.assertEqual(self.summary["duplicate_rows"], 0)

    def test_class_counts_and_imbalance(self):
        expected = {"unacc": 1210, "acc": 384, "good": 69, "vgood": 65}
        self.assertEqual(self.summary["class_counts"], expected)
        self.assertEqual(self.summary["class_imbalance_ratio"], 18.62)

    def test_all_classes_present(self):
        self.assertEqual(
            set(self.frame["class"].unique().tolist()),
            set(CLASS_ORDER),
        )


class TestMetricsAndStatistics(unittest.TestCase):
    def test_perfect_metrics(self):
        y_true = ["unacc", "acc", "good", "vgood"]
        metrics = compute_metrics(y_true, y_true)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["f1_macro"], 1.0)
        self.assertEqual(metrics["confusion_matrix"], np.eye(4, dtype=int).tolist())

    def test_known_confusion_matrix(self):
        y_true = ["unacc", "unacc", "acc", "good", "vgood"]
        y_pred = ["unacc", "acc", "acc", "good", "acc"]
        metrics = compute_metrics(y_true, y_pred)
        self.assertAlmostEqual(metrics["accuracy"], 3 / 5)
        self.assertEqual(metrics["confusion_matrix"][0], [1, 1, 0, 0])
        self.assertEqual(metrics["per_class"]["unacc"]["support"], 2)

    def test_mcnemar_hand_computed(self):
        y_true = ["unacc"] * 100
        predictions_a = ["unacc"] * 100
        predictions_b = ["unacc"] * 100
        for index in range(88, 98):
            predictions_b[index] = "acc"      # Algorithm 1 only correct
        for index in range(98, 100):
            predictions_a[index] = "acc"      # Algorithm 2 only correct

        result = mcnemar_test(y_true, predictions_a, predictions_b)
        self.assertEqual(result["both_correct"], 88)
        self.assertEqual(result["a_correct_b_wrong"], 10)
        self.assertEqual(result["a_wrong_b_correct"], 2)
        self.assertEqual(result["both_wrong"], 0)
        self.assertEqual(result["discordant_pairs"], 12)
        self.assertAlmostEqual(result["statistic"], 49 / 12)
        self.assertAlmostEqual(result["exact_p_value"], 158 / 4096)
        self.assertTrue(result["significant_at_0_05"])

    def test_mcnemar_without_discordance(self):
        y_true = ["unacc"] * 10
        result = mcnemar_test(y_true, y_true, y_true)
        self.assertEqual(result["discordant_pairs"], 0)
        self.assertEqual(result["statistic"], 0.0)
        self.assertEqual(result["p_value"], 1.0)
        self.assertIsNone(result["exact_p_value"])


class TestPublishedHoldoutRegression(unittest.TestCase):
    """Lock the reported hold-out result so later edits cannot drift silently."""

    def test_holdout_accuracy_and_mcnemar(self):
        result = holdout_experiment(load_dataset(), test_size=0.20, random_state=42)
        self.assertEqual(result["train_size"], 1382)
        self.assertEqual(result["test_size"], 346)
        self.assertEqual(result["thresholds"], [15, 55, 85])
        self.assertAlmostEqual(
            result["metrics"]["Algorithm 1 (HDL)"]["accuracy"],
            0.9508670520231214,
            places=10,
        )
        self.assertAlmostEqual(
            result["metrics"]["Algorithm 2 (WSES)"]["accuracy"],
            0.9219653179190751,
            places=10,
        )
        self.assertEqual(result["mcnemar"]["discordant_pairs"], 44)
        self.assertAlmostEqual(result["mcnemar"]["statistic"], 1.8409090909, places=8)
        self.assertAlmostEqual(result["mcnemar"]["p_value"], 0.174844, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
