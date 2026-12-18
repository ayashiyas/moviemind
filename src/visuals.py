"""
Matplotlib / Seaborn charts for MovieMind.

All figures use a dark cinematic style that matches the Streamlit theme and
are saved as PNG files in results/plots/ (the app displays those files).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")          # no display needed (works in train.py and Streamlit)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config

BG, CARD, TEXT, MUTED, GRID = "#0B0B14", "#151526", "#E5E7EB", "#9CA3AF", "#2A2A40"
PURPLE, BLUE, PINK, TEAL = "#8B5CF6", "#3B82F6", "#EC4899", "#14B8A6"
GENRE_COLORS = {"Action": "#F97316", "Comedy": "#FACC15", "Romance": "#EC4899",
                "Horror": "#EF4444", "Sci-Fi": "#06B6D4", "Mystery": "#8B5CF6"}
MODEL_COLORS = {"Naive Bayes": "#F59E0B", "Logistic Regression": PURPLE, "SVM": BLUE}
CMAP = sns.light_palette(PURPLE, as_cmap=True)


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": CARD, "savefig.facecolor": BG,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "axes.titleweight": "bold", "axes.titlesize": 13, "axes.grid": True,
        "grid.color": GRID, "grid.alpha": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": TEXT, "legend.facecolor": CARD, "legend.edgecolor": GRID,
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    })


def _save(fig, name: str):
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.PLOTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Corpus plots
# --------------------------------------------------------------------------
def plot_primary_genre_distribution(df: pd.DataFrame):
    _style()
    counts = df[config.PRIMARY_COLUMN].value_counts().reindex(config.GENRES)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(counts.index, counts.values, color=[GENRE_COLORS[g] for g in counts.index])
    ax.bar_label(bars, color=TEXT, padding=3)
    ax.set_title("Movies per primary genre")
    ax.set_ylabel("Number of movies")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, counts.max() * 1.15)
    return _save(fig, "primary_genre_distribution.png")


def plot_description_lengths(df: pd.DataFrame):
    _style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(df["word_count"], bins=range(int(df["word_count"].min()), int(df["word_count"].max()) + 2),
                 color=PURPLE, edgecolor=BG, ax=ax)
    mean = df["word_count"].mean()
    ax.axvline(mean, color=PINK, linestyle="--", label=f"Mean = {mean:.1f} words")
    ax.set_title("Description length distribution")
    ax.set_xlabel("Words per description")
    ax.set_ylabel("Number of movies")
    ax.legend()
    return _save(fig, "description_length_distribution.png")


def plot_label_cardinality(df: pd.DataFrame):
    """Single-label vs multi-label: overall donut + stacked bar per primary genre."""
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 1.4]})
    n_single, n_multi = int((~df["is_multi_label"]).sum()), int(df["is_multi_label"].sum())
    ax1.pie([n_single, n_multi], labels=[f"Single-label\n({n_single})", f"Multi-label\n({n_multi})"],
            colors=[BLUE, PINK], startangle=90, wedgeprops={"width": 0.4, "edgecolor": BG},
            textprops={"color": TEXT}, autopct="%1.1f%%", pctdistance=0.8)
    ax1.set_title("Single-label vs multi-label")
    ct = pd.crosstab(df[config.PRIMARY_COLUMN], df["is_multi_label"]).reindex(config.GENRES).fillna(0)
    ct = ct.rename(columns={False: "Single-label", True: "Multi-label"})
    for col in ("Single-label", "Multi-label"):
        if col not in ct:
            ct[col] = 0
    ct[["Single-label", "Multi-label"]].plot(kind="bar", stacked=True, color=[BLUE, PINK], ax=ax2,
                                             edgecolor=BG, width=0.7)
    ax2.set_title("Label type by primary genre")
    ax2.set_xlabel("")
    ax2.set_ylabel("Number of movies")
    ax2.tick_params(axis="x", rotation=0)
    ax2.grid(axis="x", visible=False)
    ax2.legend(title="")
    return _save(fig, "single_vs_multi_label.png")


# --------------------------------------------------------------------------
# Model plots
# --------------------------------------------------------------------------
def plot_model_comparison(comp: pd.DataFrame):
    metrics = ["Subset Accuracy", "Primary-Genre Accuracy", "F1 (micro)", "F1 (macro)"]
    _style()
    fig, ax = plt.subplots(figsize=(10, 5))
    x, w = np.arange(len(metrics)), 0.26
    for i, (_, row) in enumerate(comp.iterrows()):
        bars = ax.bar(x + (i - 1) * w, [row[m] for m in metrics], w, label=row["Model"],
                      color=MODEL_COLORS.get(row["Model"], PURPLE))
        ax.bar_label(bars, fmt="%.2f", color=TEXT, fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.25)
    ax.set_title("Model performance comparison (test set)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=3)
    return _save(fig, "model_performance_comparison.png")


def plot_precision_recall_f1(comp: pd.DataFrame):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, avg in zip(axes, ["micro", "macro"]):
        cols = [f"Precision ({avg})", f"Recall ({avg})", f"F1 ({avg})"]
        x, w = np.arange(3), 0.26
        for i, (_, row) in enumerate(comp.iterrows()):
            bars = ax.bar(x + (i - 1) * w, [row[c] for c in cols], w, label=row["Model"],
                          color=MODEL_COLORS.get(row["Model"], PURPLE))
            ax.bar_label(bars, fmt="%.2f", color=TEXT, fontsize=8, padding=2)
        ax.set_xticks(x)
        ax.set_xticklabels(["Precision", "Recall", "F1-score"])
        ax.set_ylim(0, 1.25)
        ax.set_title(f"{avg.capitalize()}-averaged")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper center", ncol=3)
    fig.suptitle("Precision, recall and F1-score by model", color=TEXT, fontweight="bold")
    return _save(fig, "precision_recall_f1_comparison.png")


def plot_per_label_f1(per_label: dict, genres: list[str]):
    """Heatmap: F1 of every genre for every model."""
    _style()
    data = pd.DataFrame({m: t.set_index("Genre")["F1"] for m, t in per_label.items()}).reindex(genres)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    sns.heatmap(data, annot=True, fmt=".2f", cmap=CMAP, vmin=0, vmax=1, ax=ax,
                cbar_kws={"label": "F1-score"}, linewidths=1, linecolor=BG,
                annot_kws={"color": "#111"})
    ax.set_title("Per-genre F1-score")
    ax.grid(False)
    ax.tick_params(axis="x", rotation=0)
    return _save(fig, "per_genre_f1_heatmap.png")


def plot_multilabel_confusions(model_name: str, mcm: np.ndarray, genres: list[str]):
    """One 2x2 confusion matrix per genre ([[TN, FP], [FN, TP]])."""
    from .prediction import slugify
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    for ax, genre, cm in zip(axes.ravel(), genres, mcm):
        sns.heatmap(cm, annot=True, fmt="d", cmap=CMAP, cbar=False, ax=ax, linewidths=1,
                    linecolor=BG, annot_kws={"color": "#111", "fontsize": 12},
                    xticklabels=["Not " + genre, genre], yticklabels=["Not " + genre, genre])
        ax.set_title(genre)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.grid(False)
    fig.suptitle(f"{model_name}: per-genre confusion matrices", color=TEXT, fontweight="bold")
    return _save(fig, f"confusion_matrices_{slugify(model_name)}.png")


def plot_primary_confusions(matrices: dict, genres: list[str]):
    """6x6 confusion matrices (true primary genre vs top predicted genre) for all models."""
    _style()
    fig, axes = plt.subplots(1, len(matrices), figsize=(6 * len(matrices), 5.2))
    axes = np.atleast_1d(axes)
    for ax, (name, cm) in zip(axes, matrices.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap=CMAP, cbar=False, ax=ax, linewidths=1,
                    linecolor=BG, xticklabels=genres, yticklabels=genres,
                    annot_kws={"color": "#111"})
        ax.set_title(name)
        ax.set_xlabel("Predicted (top genre)")
        ax.set_ylabel("True primary genre")
        ax.grid(False)
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Primary-genre confusion matrices (test set)", color=TEXT, fontweight="bold")
    return _save(fig, "primary_genre_confusion_matrices.png")
