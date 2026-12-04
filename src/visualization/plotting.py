from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

PALETTE = {
    "primary": "#2F5D8A",
    "secondary": "#E07A3F",
    "accent": "#3F9E8F",
    "danger": "#C44B4B",
    "muted": "#8A94A6",
    "dark": "#1F2A37",
}
CATEGORICAL_PALETTE = [
    "#2F5D8A", "#E07A3F", "#3F9E8F", "#C44B4B", "#8E6BBF",
    "#D4A72C", "#5C7C99", "#A0522D", "#6C8E3E", "#B05A8A",
]
MODEL_COLORS = {
    "Dummy (Median)": "#8A94A6",
    "Linear Regression": "#2F5D8A",
    "Ridge": "#3F9E8F",
    "Lasso": "#8E6BBF",
    "Decision Tree": "#D4A72C",
    "Random Forest": "#E07A3F",
    "Extra Trees": "#C44B4B",
    "Random Forest (tuned)": "#B8561F",
    "Extra Trees (tuned)": "#8C2F2F",
    "Gradient Boosting": "#6C8E3E",
    "HistGradientBoosting": "#3F9E8F",
    "XGBoost": "#1F6F8B",
    "LightGBM": "#8E6BBF",
}

def set_style():
    sns.set_theme(style="whitegrid", context="notebook", palette=CATEGORICAL_PALETTE)
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "figure.figsize": (10, 5),
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "grid.alpha": 0.35,
    })

def save_figure(fig, directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", bbox_inches="tight", facecolor="white")

def compact_formatter(prefix="", suffix=""):
    def format_value(value, _position=None):
        magnitude = abs(value)
        if magnitude >= 1e9:
            text = f"{value / 1e9:.1f}B"
        elif magnitude >= 1e6:
            text = f"{value / 1e6:.1f}M"
        elif magnitude >= 1e3:
            text = f"{value / 1e3:.0f}K"
        else:
            text = f"{value:.0f}"
        return f"{prefix}{text}{suffix}"
    return mticker.FuncFormatter(format_value)

def annotate_bars(ax, fmt="{:.0f}", fontsize=9, horizontal=False):
    for patch in ax.patches:
        if horizontal:
            width = patch.get_width()
            if np.isfinite(width) and width != 0:
                ax.annotate(
                    fmt.format(width),
                    (width, patch.get_y() + patch.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=fontsize, color=PALETTE["dark"],
                )
        else:
            height = patch.get_height()
            if np.isfinite(height) and height != 0:
                ax.annotate(
                    fmt.format(height),
                    (patch.get_x() + patch.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=fontsize, color=PALETTE["dark"],
                )

def plot_missing_bar(df, ax=None, title="Missing values per column"):
    ax = ax or plt.gca()
    missing = (df.isna().mean() * 100).sort_values(ascending=True)
    colors = [PALETTE["danger"] if value > 0 else PALETTE["accent"] for value in missing]
    ax.barh(missing.index, missing.values, color=colors)
    ax.set_xlabel("Missing (%)")
    ax.set_title(title)
    for index, value in enumerate(missing.values):
        ax.text(value + 0.3, index, f"{value:.1f}%", va="center", fontsize=9)
    return ax

def plot_correlation_heatmap(df, columns, ax=None, method="spearman", title=None):
    ax = ax or plt.gca()
    corr = df[columns].corr(method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        vmin=-1, vmax=1, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
        annot_kws={"fontsize": 8},
    )
    ax.set_title(title or f"{method.title()} correlation")
    return ax

def plot_predicted_vs_actual(ax, y_true, y_pred, title, color):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1, None)
    ax.scatter(y_true, y_pred, s=9, alpha=0.35, color=color, edgecolor="none")
    low = min(y_true.min(), y_pred.min())
    high = max(y_true.max(), y_pred.max())
    ax.plot([low, high], [low, high], color=PALETTE["dark"], linewidth=1.2, linestyle="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("Actual price")
    ax.set_ylabel("Predicted price")

def plot_residuals(ax, y_true, y_pred, title, color):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1, None)
    residual = np.log(y_pred) - np.log(y_true)
    ax.scatter(y_pred, residual, s=9, alpha=0.35, color=color, edgecolor="none")
    ax.axhline(0, color=PALETTE["dark"], linewidth=1.2, linestyle="--")
    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("Predicted price")
    ax.set_ylabel("log(pred) - log(actual)")
