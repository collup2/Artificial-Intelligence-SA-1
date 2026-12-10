"""
Settings for the car acceptability comparison.

Paths, dataset details and experiment defaults live here so the rest of the
code does not repeat them. Change a value once and every script picks it up.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
PAPER_DIR = PROJECT_ROOT / "paper"

DATA_PATH = DATA_DIR / "car.data"
SAMPLE_PATH = DATA_DIR / "car_sample.csv"
RESULTS_PATH = OUTPUT_DIR / "results.json"
METRICS_CSV_PATH = OUTPUT_DIR / "metrics_summary.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "predictions.csv"
RUN_LOG_PATH = OUTPUT_DIR / "run_log.txt"
PAPER_PATH = PROJECT_ROOT / "CPU5006_RuleBased_AI_Research_Paper.docx"

# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------
UCI_CAR_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
)
DATASET_DOI = "10.24432/C5JP48"
DATASET_CITATION = "Bohanec, M. (1988) Car Evaluation [Dataset]. UCI Machine Learning Repository."

FEATURE_COLUMNS = [
    "buying",
    "maint",
    "doors",
    "persons",
    "lug_boot",
    "safety",
]
TARGET_COLUMN = "class"
COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

# The classes are ordinal (worst to best), so keep this order fixed.
CLASS_ORDER = ["unacc", "acc", "good", "vgood"]
CLASS_LABELS = {
    "unacc": "Unacceptable",
    "acc": "Acceptable",
    "good": "Good",
    "vgood": "Very good",
}

# Values allowed by the UCI data description.
DOMAIN_VALUES = {
    "buying": ["vhigh", "high", "med", "low"],
    "maint": ["vhigh", "high", "med", "low"],
    "doors": ["2", "3", "4", "5more"],
    "persons": ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety": ["low", "med", "high"],
    "class": CLASS_ORDER,
}

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Starting thresholds for Algorithm 2. They come from the expert design,
# but the experiment recalibrates them on each training split to check how
# sensitive the result is.
A2_DEFAULT_THRESHOLDS = (15, 55, 85)

# Search space for recalibration: start, stop (exclusive), step.
A2_THRESHOLD_GRID = {
    "unacc_acc": range(0, 31, 1),
    "acc_good": range(40, 71, 1),
    "good_vgood": range(75, 101, 1),
}

# Shared figure colours, chosen to stay readable in colour-blind-friendly prints.
PALETTE = {
    "unacc": "#B2182B",
    "acc": "#EF8A62",
    "good": "#67A9CF",
    "vgood": "#2166AC",
    "algo1": "#1B7837",
    "algo2": "#762A83",
    "neutral": "#4D4D4D",
    "light": "#F2F2F2",
}


def ensure_directories() -> None:
    """Make sure the output folders exist before anything writes to them."""
    for directory in (DATA_DIR, OUTPUT_DIR, FIGURE_DIR, TABLE_DIR, PAPER_DIR):
        directory.mkdir(parents=True, exist_ok=True)
