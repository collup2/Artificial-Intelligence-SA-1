"""
Figures for the CPU5006 paper.

Each function writes a 300 dpi PNG to ``outputs/figures``. The shared style
keeps fonts and colours consistent across all seven figures.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from .config import CLASS_LABELS, CLASS_ORDER, FIGURE_DIR, PALETTE

# ---------------------------------------------------------------------------
# Shared plot style
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    }
)


def _save(fig: plt.Figure, filename: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / filename
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def _box(
    ax,
    x,
    y,
    width,
    height,
    text,
    facecolor="#FFFFFF",
    edgecolor="#333333",
    fontsize=9.5,
    bold=False,
    rounded=True,
):
    """Draw a labelled box centred on (x, y)."""
    boxstyle = "round,pad=0.02,rounding_size=1.2" if rounded else "square,pad=0.02"
    patch = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle=boxstyle,
        linewidth=1.2,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#1A1A1A",
        zorder=3,
        wrap=True,
    )


def _diamond(ax, x, y, width, height, text, facecolor="#FFF6E5", edgecolor="#8A5A00"):
    """Draw a decision diamond centred on (x, y)."""
    points = [
        (x, y + height / 2),
        (x + width / 2, y),
        (x, y - height / 2),
        (x - width / 2, y),
    ]
    patch = Polygon(
        points,
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.3,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=9.2, zorder=3)


def _arrow(ax, start, end, label=None, color="#333333", style="-|>", rad=0.0):
    """Draw a curved or straight arrow between two points."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=13,
        linewidth=1.2,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2,
        shrinkB=2,
        zorder=1,
    )
    ax.add_patch(arrow)
    if label:
        ax.text(
            (start[0] + end[0]) / 2,
            (start[1] + end[1]) / 2 + 1.8,
            label,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=color,
            style="italic",
        )


# ---------------------------------------------------------------------------
# Descriptive figures
# ---------------------------------------------------------------------------
def plot_class_distribution(frame: pd.DataFrame, filename="fig1_class_distribution.png"):
    """Bar chart of the four target classes with counts and percentages."""
    counts = frame["class"].value_counts().reindex(CLASS_ORDER)
    percentages = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    bars = ax.bar(
        [CLASS_LABELS[c] for c in CLASS_ORDER],
        counts.values,
        color=[PALETTE[c] for c in CLASS_ORDER],
        edgecolor="white",
        linewidth=0.8,
        width=0.62,
    )
    for bar, count, pct in zip(bars, counts.values, percentages.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 18,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    ax.set_ylabel("Number of cars")
    ax.set_xlabel("Car acceptability class")
    ax.set_title("Class distribution in the Car Evaluation dataset (n = 1,728)")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="x", visible=False)
    return _save(fig, filename)


def plot_score_distribution(
    predictions: pd.DataFrame,
    thresholds: tuple[int, int, int],
    filename="fig4_score_distribution.png",
):
    """Overlaid histograms of Algorithm 2 evidence scores by true class."""
    scores = predictions["score_algorithm_2"].to_numpy()
    labels = predictions["class"].to_numpy()
    bins = np.arange(-230, 121, 10)

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for label in CLASS_ORDER:
        subset = scores[labels == label]
        ax.hist(
            subset,
            bins=bins,
            alpha=0.55,
            label=f"{CLASS_LABELS[label]} (n={len(subset)})",
            color=PALETTE[label],
            edgecolor="white",
            linewidth=0.4,
        )

    for value, name in zip(
        thresholds, ["unacc/acc", "acc/good", "good/vgood"]
    ):
        ax.axvline(
            value,
            color="#222222",
            linestyle="--",
            linewidth=1.2,
            alpha=0.9,
        )
        ax.text(
            value,
            0.985,
            str(value),
            fontsize=8,
            va="top",
            ha="center",
            transform=ax.get_xaxis_transform(),
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
        )

    ax.set_ylim(0, max(ax.get_ylim()[1], 36))
    ax.set_xlabel("Weighted evidence score")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Algorithm 2 scores on the hold-out set")
    ax.legend(loc="upper left", fontsize=8.4, ncol=2)
    ax.grid(axis="x", visible=False)
    return _save(fig, filename)


# ---------------------------------------------------------------------------
# Performance figures
# ---------------------------------------------------------------------------
def plot_performance_comparison(results: dict, filename="fig5_accuracy_comparison.png"):
    """Grouped bars for accuracy, macro F1 and weighted F1 on the hold-out set."""
    algorithms = list(results["holdout"]["metrics"].keys())
    metric_keys = ["accuracy", "f1_macro", "f1_weighted"]
    metric_labels = ["Accuracy", "Macro F1", "Weighted F1"]

    values = {
        algorithm: [
            results["holdout"]["metrics"][algorithm][key] for key in metric_keys
        ]
        for algorithm in algorithms
    }

    x = np.arange(len(metric_labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(6.9, 4.1))
    colours = [PALETTE["algo1"], PALETTE["algo2"]]

    for index, algorithm in enumerate(algorithms):
        offset = (index - 0.5) * width
        bars = ax.bar(
            x + offset,
            values[algorithm],
            width,
            label=algorithm,
            color=colours[index],
            edgecolor="white",
            linewidth=0.8,
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Hold-out performance of the two rule-based algorithms")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.grid(axis="x", visible=False)
    return _save(fig, filename)


def plot_per_class_f1(results: dict, filename="fig6_per_class_f1.png"):
    """Grouped bars of per-class F1 for both algorithms."""
    algorithms = list(results["holdout"]["metrics"].keys())
    x = np.arange(len(CLASS_ORDER))
    width = 0.34
    colours = [PALETTE["algo1"], PALETTE["algo2"]]

    fig, ax = plt.subplots(figsize=(6.9, 4.1))
    for index, algorithm in enumerate(algorithms):
        per_class = results["holdout"]["metrics"][algorithm]["per_class"]
        values = [per_class[label]["f1"] for label in CLASS_ORDER]
        bars = ax.bar(
            x + (index - 0.5) * width,
            values,
            width,
            label=algorithm,
            color=colours[index],
            edgecolor="white",
            linewidth=0.8,
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_LABELS[c] for c in CLASS_ORDER])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1-score")
    ax.set_title("Class-level F1-scores on the hold-out set")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.grid(axis="x", visible=False)
    return _save(fig, filename)


def plot_confusion_matrices(results: dict, filename="fig7_confusion_matrices.png"):
    """Side-by-side confusion matrices with absolute counts."""
    algorithms = list(results["holdout"]["metrics"].keys())
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))

    for index, (ax, algorithm) in enumerate(zip(axes, algorithms)):
        matrix = np.array(
            results["holdout"]["metrics"][algorithm]["confusion_matrix"]
        )
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels([CLASS_LABELS[c] for c in CLASS_ORDER], rotation=30, ha="right")
        ax.set_yticklabels([CLASS_LABELS[c] for c in CLASS_ORDER])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class" if index == 0 else "")
        ax.set_title(algorithm.replace("Algorithm ", "Alg. "), fontsize=11)
        ax.grid(False)

        threshold = matrix.max() / 2
        for row in range(4):
            for column in range(4):
                value = matrix[row, column]
                ax.text(
                    column,
                    row,
                    f"{value}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if value > threshold else "#1A1A1A",
                    fontweight="bold" if row == column else "normal",
                )

    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.03, label="Count")
    fig.suptitle(
        "Confusion matrices for the hold-out set (n = 346)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    return _save(fig, filename)


# ---------------------------------------------------------------------------
# Conceptual diagrams
# ---------------------------------------------------------------------------
def plot_system_architecture(filename="fig2_system_architecture.png"):
    """Pipeline diagram from raw UCI data to reported outcomes."""
    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    boxes = [
        (10, 50, 15, 22, "1. Data acquisition\nUCI car.data\n1,728 records", "#E8F1FA"),
        (30, 50, 15, 22, "2. Validation\n6 categorical features\nno missing values", "#E8F1FA"),
        (50, 50, 15, 22, "3. Stratified split\n80% training\n20% hold-out", "#E8F1FA"),
        (72, 68, 18, 18, "Algorithm 1\nHierarchical\ndecision list", "#E6F2E6"),
        (72, 32, 18, 18, "Algorithm 2\nWeighted scoring\nexpert system", "#F3E8F7"),
        (91, 50, 15, 22, "4. Evaluation\nmetrics, CV,\nMcNemar", "#FFF2D9"),
    ]
    for x, y, width, height, text, colour in boxes:
        _box(ax, x, y, width, height, text, facecolor=colour, fontsize=9)

    _arrow(ax, (17.5, 50), (22.5, 50))
    _arrow(ax, (37.5, 50), (42.5, 50))
    _arrow(ax, (57.5, 58), (63, 66))
    _arrow(ax, (57.5, 42), (63, 34))
    _arrow(ax, (81, 66), (85, 58))
    _arrow(ax, (81, 34), (85, 42))

    ax.text(
        50,
        12,
        "Outputs: metrics tables  |  confusion matrices  |  calibrated thresholds  |  figures  |  research paper",
        ha="center",
        va="center",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F7F7F7", edgecolor="#CCCCCC"),
    )
    ax.text(
        50,
        92,
        "Reproducible rule-based AI pipeline",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
    )
    return _save(fig, filename)


def plot_decision_flowchart(filename="fig3_decision_flowchart.png"):
    """Conceptual flowchart of Algorithm 1's ordered decision logic."""
    fig, ax = plt.subplots(figsize=(9.6, 6.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    _box(
        ax,
        50,
        92,
        54,
        9,
        "Input: buying, maint, doors, persons, lug_boot, safety",
        facecolor="#E8F1FA",
        fontsize=10,
        bold=True,
    )
    _box(
        ax,
        50,
        73,
        70,
        16,
        "Stage 1 — Non-compensatory vetoes (R1–R5)\n"
        "R1 safety = low   |   R2 persons = 2   |   R3 two doors + small boot + 3+ passengers\n"
        "R4 buying = vhigh & maint high/vhigh   |   R5 buying = high & maint = vhigh",
        facecolor="#FDE9E9",
        edgecolor="#8B1A1A",
        fontsize=8.9,
    )
    _diamond(ax, 50, 54, 22, 12, "Any veto\ntriggered?")
    _box(
        ax,
        84,
        54,
        21,
        10,
        "unacc\nUnacceptable",
        facecolor="#F4C7C3",
        edgecolor="#8B1A1A",
        bold=True,
    )
    _box(
        ax,
        50,
        34,
        68,
        15,
        "Stage 2 — Positive classification (R6–R8)\n"
        "R6 high safety + low cost + high comfort → vgood\n"
        "R7 high safety + affordable cost → good\n"
        "R8 medium safety + affordable cost + high comfort → good",
        facecolor="#E6F2E6",
        edgecolor="#1B5E20",
        fontsize=8.9,
    )
    _box(
        ax,
        21,
        13,
        22,
        9,
        "vgood\nVery good",
        facecolor="#C7DBF0",
        edgecolor="#1B4F72",
        bold=True,
    )
    _box(
        ax,
        50,
        13,
        19,
        9,
        "good\nGood",
        facecolor="#D6EAF8",
        edgecolor="#1B4F72",
        bold=True,
    )
    _box(
        ax,
        80,
        13,
        21,
        9,
        "acc\nAcceptable (R9 default)",
        facecolor="#FCE4D6",
        edgecolor="#8A4B08",
        bold=True,
    )

    _arrow(ax, (50, 87.5), (50, 81))
    _arrow(ax, (50, 65), (50, 60))
    _arrow(ax, (61.2, 54), (73.4, 54))
    ax.text(67.5, 57.2, "Yes", fontsize=8.5, style="italic")
    ax.text(46, 45.2, "No", fontsize=8.5, style="italic")
    _arrow(ax, (50, 48), (50, 42))
    _arrow(ax, (30, 26.5), (21, 18))
    _arrow(ax, (50, 26.5), (50, 18))
    _arrow(ax, (70, 26.5), (80, 18))

    ax.text(
        50,
        4,
        "Rules are evaluated top-to-bottom; the first matching rule assigns the class.",
        ha="center",
        va="center",
        fontsize=9,
        style="italic",
        color="#333333",
    )
    return _save(fig, filename)
