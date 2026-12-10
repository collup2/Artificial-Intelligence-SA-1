"""
The two rule-based classifiers used in the study.

Algorithm 1 is an ordered decision list: it checks rules from top to bottom
and stops at the first match. Safety and capacity act as hard constraints,
so a cheap or comfortable car cannot make up for either.

Algorithm 2 is a weighted scoring system: independent rules add or subtract
evidence, and three thresholds turn the total into a class. Here a strong
attribute can offset a weak one.

AI assistance was used for part of the drafting; the rule design and results
were reviewed by the author.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from .config import A2_DEFAULT_THRESHOLDS, CLASS_ORDER

# ---------------------------------------------------------------------------
# Shared domain knowledge
# ---------------------------------------------------------------------------
# Price combinations grouped roughly the way the DEX model treats them.
# Each pair is (buying, maintenance).
AFFORDABLE_PAIRS = {
    ("low", "low"),
    ("low", "med"),
    ("med", "low"),
}
LOW_COST_PAIRS = AFFORDABLE_PAIRS | {
    ("low", "high"),
    ("med", "med"),
}
MID_COST_PAIRS = {
    ("low", "vhigh"),
    ("med", "high"),
    ("high", "low"),
    ("high", "med"),
    ("vhigh", "low"),
    ("vhigh", "med"),
}


def price_pair(frame: pd.DataFrame) -> pd.Series:
    """Return a Series of ``buying-maint`` tuples for each row."""
    return pd.Series(
        list(zip(frame["buying"], frame["maint"])),
        index=frame.index,
    )


def comfort_high(frame: pd.DataFrame) -> pd.Series:
    """
    Operational definition of high comfort.

    A big boot is always high comfort. A medium boot is high comfort when
    the car has at least four doors, or three doors and capacity for more
    than four passengers. This mirrors the comfort branch of the DEX model.
    """
    return (
        (frame["lug_boot"] == "big")
        | (
            (frame["lug_boot"] == "med")
            & (
                frame["doors"].isin(["4", "5more"])
                | ((frame["doors"] == "3") & (frame["persons"] == "more"))
            )
        )
    )


def soft_comfort(frame: pd.DataFrame) -> pd.Series:
    """Medium comfort: a medium boot, or a small boot with more than two doors."""
    return (~comfort_high(frame)) & (
        (frame["lug_boot"] == "med")
        | ((frame["lug_boot"] == "small") & (frame["doors"] != "2"))
    )


# ---------------------------------------------------------------------------
# Algorithm 1: ordered decision list
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DecisionRule:
    """One ordered rule in the hierarchical decision list."""

    rule_id: str
    condition_text: str
    conclusion: str
    rationale: str
    condition: Callable[[pd.Series], bool] = field(repr=False)


class HierarchicalDecisionList:
    """
    Fixed decision list built from domain knowledge.

    The first rule that fires decides the class. Order matters: safety and
    capacity come first, then comfort and price preferences. Nothing is
    learned from the data.
    """

    name = "Algorithm 1: Hierarchical Decision List"
    short_name = "HDL"

    def __init__(self) -> None:
        self.rules: list[DecisionRule] = self._build_rules()

    @staticmethod
    def _build_rules() -> list[DecisionRule]:
        def pair_in(row: pd.Series, pairs: set[tuple[str, str]]) -> bool:
            return (row["buying"], row["maint"]) in pairs

        def high_comfort(row: pd.Series) -> bool:
            if row["lug_boot"] == "big":
                return True
            if row["lug_boot"] != "med":
                return False
            return row["doors"] in {"4", "5more"} or (
                row["doors"] == "3" and row["persons"] == "more"
            )

        return [
            DecisionRule(
                "R1",
                "safety = low",
                "unacc",
                "Safety veto: a car with low estimated safety is never acceptable.",
                lambda r: r["safety"] == "low",
            ),
            DecisionRule(
                "R2",
                "persons = 2",
                "unacc",
                "Capacity veto: two-seat cars fail the minimum family-capacity requirement.",
                lambda r: r["persons"] == "2",
            ),
            DecisionRule(
                "R3",
                "doors = 2 AND lug_boot = small AND persons = more",
                "unacc",
                "Comfort veto: three or more passengers cannot be carried comfortably.",
                lambda r: (
                    r["doors"] == "2"
                    and r["lug_boot"] == "small"
                    and r["persons"] == "more"
                ),
            ),
            DecisionRule(
                "R4",
                "buying = vhigh AND maint in {high, vhigh}",
                "unacc",
                "Extreme ownership cost veto.",
                lambda r: r["buying"] == "vhigh"
                and r["maint"] in {"high", "vhigh"},
            ),
            DecisionRule(
                "R5",
                "buying = high AND maint = vhigh",
                "unacc",
                "Extreme maintenance cost veto.",
                lambda r: r["buying"] == "high" and r["maint"] == "vhigh",
            ),
            DecisionRule(
                "R6",
                "safety = high AND price pair in LOW_COST_PAIRS AND comfort = high",
                "vgood",
                "Best-case profile: high safety, low-to-moderate cost and high comfort.",
                lambda r: (
                    r["safety"] == "high"
                    and pair_in(r, LOW_COST_PAIRS)
                    and high_comfort(r)
                ),
            ),
            DecisionRule(
                "R7",
                "safety = high AND price pair in AFFORDABLE_PAIRS",
                "good",
                "High safety with an affordable price pair is good even when comfort is not high.",
                lambda r: r["safety"] == "high"
                and pair_in(r, AFFORDABLE_PAIRS),
            ),
            DecisionRule(
                "R8",
                "safety = med AND price pair in AFFORDABLE_PAIRS AND comfort = high",
                "good",
                "High comfort and affordability compensate for medium safety.",
                lambda r: (
                    r["safety"] == "med"
                    and pair_in(r, AFFORDABLE_PAIRS)
                    and high_comfort(r)
                ),
            ),
            DecisionRule(
                "R9",
                "otherwise",
                "acc",
                "Default class for cars that pass the vetoes but do not qualify as good.",
                lambda r: True,
            ),
        ]

    def predict_one(self, row: pd.Series) -> str:
        """Return the class of one row and stop at the first matching rule."""
        for rule in self.rules:
            if rule.condition(row):
                return rule.conclusion
        return "acc"  # R9 always matches, so this is only a safety net.

    def explain(self, row: pd.Series) -> dict:
        """Return the fired rule and its rationale for one row."""
        for rule in self.rules:
            if rule.condition(row):
                return {
                    "rule_id": rule.rule_id,
                    "condition": rule.condition_text,
                    "conclusion": rule.conclusion,
                    "rationale": rule.rationale,
                }
        return {"rule_id": "R9", "condition": "otherwise", "conclusion": "acc"}

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predict an array of labels for a DataFrame."""
        return np.array(
            [self.predict_one(row) for _, row in frame.iterrows()],
            dtype=object,
        )

    def rules_for_table(self) -> list[dict]:
        """Return serialisable rule metadata for tables and documentation."""
        return [
            {
                "rule_id": rule.rule_id,
                "condition": rule.condition_text,
                "conclusion": rule.conclusion,
                "rationale": rule.rationale,
            }
            for rule in self.rules
        ]


# ---------------------------------------------------------------------------
# Algorithm 2: weighted scoring expert system
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScoringRule:
    """One weighted if-then rule in the expert scoring system."""

    rule_id: str
    condition_text: str
    weight: int
    condition: Callable[[pd.DataFrame], pd.Series] = field(repr=False)
    rationale: str = ""


class WeightedScoringExpertSystem:
    """
    Compensatory expert scoring system.

    Each active rule adds its weight, and the total is mapped to a class with
    three cut-points. The default thresholds come from the expert design;
    they can also be recalibrated on a training partition with
    :meth:`calibrate_thresholds`.
    """

    name = "Algorithm 2: Weighted Scoring Expert System"
    short_name = "WSES"

    def __init__(
        self,
        thresholds: Sequence[int] = A2_DEFAULT_THRESHOLDS,
    ) -> None:
        self.thresholds = tuple(int(value) for value in thresholds)
        if len(self.thresholds) != 3 or not (
            self.thresholds[0] < self.thresholds[1] < self.thresholds[2]
        ):
            raise ValueError("Thresholds must be three increasing integers.")
        self.rules: list[ScoringRule] = self._build_rules()

    @staticmethod
    def _build_rules() -> list[ScoringRule]:
        def rule(
            rule_id: str,
            condition_text: str,
            weight: int,
            condition: Callable[[pd.DataFrame], pd.Series],
            rationale: str,
        ) -> ScoringRule:
            return ScoringRule(
                rule_id, condition_text, weight, condition, rationale
            )

        return [
            rule(
                "S1",
                "safety = low",
                -100,
                lambda d: d["safety"] == "low",
                "A severe safety penalty makes an unsafe car very unlikely to pass.",
            ),
            rule(
                "S2",
                "persons = 2",
                -100,
                lambda d: d["persons"] == "2",
                "Two-seat cars lose almost all practical utility points.",
            ),
            rule(
                "S3",
                "safety = high",
                30,
                lambda d: d["safety"] == "high",
                "High safety is the strongest positive evidence.",
            ),
            rule(
                "S4",
                "safety = med",
                5,
                lambda d: d["safety"] == "med",
                "Medium safety provides a small positive contribution.",
            ),
            rule(
                "S5",
                "price pair in LOW_COST_PAIRS",
                15,
                lambda d: price_pair(d).isin(LOW_COST_PAIRS),
                "Affordable purchase and maintenance costs add value.",
            ),
            rule(
                "S6",
                "price pair in neither LOW_COST_PAIRS nor MID_COST_PAIRS",
                -15,
                lambda d: ~price_pair(d).isin(LOW_COST_PAIRS | MID_COST_PAIRS),
                "Very expensive price pairs attract a penalty.",
            ),
            rule(
                "S7",
                "lug_boot = big",
                15,
                lambda d: d["lug_boot"] == "big",
                "A large boot strongly supports family practicality.",
            ),
            rule(
                "S8",
                "lug_boot = med",
                5,
                lambda d: d["lug_boot"] == "med",
                "A medium boot is mildly positive.",
            ),
            rule(
                "S9",
                "lug_boot = small",
                -5,
                lambda d: d["lug_boot"] == "small",
                "A small boot is mildly negative.",
            ),
            rule(
                "S10",
                "doors in {4, 5more}",
                5,
                lambda d: d["doors"].isin(["4", "5more"]),
                "Four or more doors improve access and comfort.",
            ),
            rule(
                "S11",
                "doors = 2",
                -5,
                lambda d: d["doors"] == "2",
                "Two doors reduce practicality.",
            ),
            rule(
                "S12",
                "persons = more",
                5,
                lambda d: d["persons"] == "more",
                "Capacity for more than four people adds utility.",
            ),
            rule(
                "S13",
                "safety = high AND price pair in LOW_COST_PAIRS AND comfort = high",
                40,
                lambda d: (
                    (d["safety"] == "high")
                    & price_pair(d).isin(LOW_COST_PAIRS)
                    & comfort_high(d)
                ),
                "The strongest positive interaction: safe, affordable and comfortable.",
            ),
            rule(
                "S14",
                "safety = high AND price pair in AFFORDABLE_PAIRS AND comfort is not high",
                25,
                lambda d: (
                    (d["safety"] == "high")
                    & price_pair(d).isin(AFFORDABLE_PAIRS)
                    & ~comfort_high(d)
                ),
                "A safe, affordable but less comfortable car is good rather than very good.",
            ),
            rule(
                "S15",
                "safety = med AND price pair in AFFORDABLE_PAIRS AND comfort = high",
                20,
                lambda d: (
                    (d["safety"] == "med")
                    & price_pair(d).isin(AFFORDABLE_PAIRS)
                    & comfort_high(d)
                ),
                "Comfort and affordability can partly compensate for medium safety.",
            ),
        ]

    # Scoring
    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """Return the total weighted evidence score for every row."""
        scores = np.zeros(len(frame), dtype=float)
        for rule in self.rules:
            active = rule.condition(frame).to_numpy(dtype=bool)
            scores += np.where(active, rule.weight, 0)
        return scores

    def predict_from_scores(self, scores: Iterable[float]) -> np.ndarray:
        """Map an array of scores to labels using the current thresholds."""
        scores = np.asarray(list(scores), dtype=float)
        low, mid, high = self.thresholds
        return np.select(
            [scores >= high, scores >= mid, scores >= low],
            ["vgood", "good", "acc"],
            default="unacc",
        )

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predict labels for a DataFrame."""
        return self.predict_from_scores(self.score(frame))

    def explain(self, row: pd.Series) -> dict:
        """Return the activated rules and total score for one row."""
        frame = row.to_frame().T
        activated = []
        total = 0
        for rule in self.rules:
            if bool(rule.condition(frame).iloc[0]):
                activated.append(
                    {
                        "rule_id": rule.rule_id,
                        "condition": rule.condition_text,
                        "weight": rule.weight,
                    }
                )
                total += rule.weight
        return {
            "score": total,
            "thresholds": self.thresholds,
            "activated_rules": activated,
            "prediction": str(self.predict(frame)[0]),
        }

    def rules_for_table(self) -> list[dict]:
        """Return serialisable rule metadata for tables and documentation."""
        return [
            {
                "rule_id": rule.rule_id,
                "condition": rule.condition_text,
                "weight": rule.weight,
                "rationale": rule.rationale,
            }
            for rule in self.rules
        ]

    # Threshold calibration
    def calibrate_thresholds(
        self,
        frame: pd.DataFrame,
        target_column: str = "class",
        grid: dict[str, range] | None = None,
    ) -> tuple[int, int, int]:
        """
        Select thresholds that maximise training accuracy.

        The search is a transparent grid search over three interpretable
        cut-points. Ties are broken by macro F1 and then by the distance to
        the a-priori expert thresholds, which discourages unstable choices.
        Only the supplied training partition is used.
        """
        from .config import A2_THRESHOLD_GRID

        grid = grid or A2_THRESHOLD_GRID
        scores = self.score(frame)
        labels = frame[target_column].to_numpy()

        best_key = (-1.0, -1.0, -1.0)
        best_thresholds = tuple(self.thresholds)

        for low, mid, high in product(
            grid["unacc_acc"], grid["acc_good"], grid["good_vgood"]
        ):
            if not (low < mid < high):
                continue
            predictions = np.select(
                [scores >= high, scores >= mid, scores >= low],
                ["vgood", "good", "acc"],
                default="unacc",
            )
            accuracy = float(np.mean(predictions == labels))
            macro_f1 = _macro_f1(labels, predictions)
            distance = abs(low - A2_DEFAULT_THRESHOLDS[0]) + abs(
                mid - A2_DEFAULT_THRESHOLDS[1]
            ) + abs(high - A2_DEFAULT_THRESHOLDS[2])
            key = (accuracy, macro_f1, -distance)
            if key > best_key:
                best_key = key
                best_thresholds = (low, mid, high)

        self.thresholds = tuple(int(value) for value in best_thresholds)
        return self.thresholds


def _macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Macro F1 without importing sklearn inside the calibration loop."""
    labels = CLASS_ORDER
    f1_scores = []
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    for label in labels:
        true_positive = np.sum((y_true == label) & (y_pred == label))
        false_positive = np.sum((y_true != label) & (y_pred == label))
        false_negative = np.sum((y_true == label) & (y_pred != label))
        precision = (
            true_positive / (true_positive + false_positive)
            if (true_positive + false_positive)
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if (true_positive + false_negative)
            else 0.0
        )
        f1_scores.append(
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
    return float(np.mean(f1_scores))
