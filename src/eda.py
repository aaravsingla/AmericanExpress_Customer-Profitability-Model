"""Reusable EDA utilities for Phases 1 and 2."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe in scripts
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

REPORTS_DIR = Path(__file__).parent.parent / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"


# ---------------------------------------------------------------------------
# Phase 1 helpers
# ---------------------------------------------------------------------------

def id_integrity(df: pd.DataFrame) -> Dict:
    """Check IDs are sequential, unique, and within expected range."""
    col = df["id"]
    n = len(df)
    expected = set(range(n))
    actual = set(col.tolist())
    return {
        "n_rows": n,
        "n_unique": col.nunique(),
        "n_duplicates": n - col.nunique(),
        "id_min": int(col.min()),
        "id_max": int(col.max()),
        "is_sequential_0_based": actual == expected,
        "missing_ids": sorted(expected - actual)[:20],
        "extra_ids": sorted(actual - expected)[:20],
    }


def dtype_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column dtype and basic numeric check table."""
    rows = []
    for col in df.columns:
        if col == "id":
            continue
        s = df[col]
        n_missing = int(s.isna().sum())
        n_present = len(s) - n_missing
        try:
            numeric = pd.to_numeric(s.dropna(), errors="raise")
            is_numeric = True
            n_non_numeric = 0
        except (ValueError, TypeError):
            is_numeric = False
            n_non_numeric = int(pd.to_numeric(s.dropna(), errors="coerce").isna().sum())
        rows.append({
            "feature": col,
            "dtype": str(s.dtype),
            "n_present": n_present,
            "n_missing": n_missing,
            "missing_pct": round(n_missing / len(s) * 100, 4),
            "is_numeric": is_numeric,
            "n_non_numeric_values": n_non_numeric,
        })
    return pd.DataFrame(rows)


def cap_detector(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """
    Detect capped/winsorised values.
    A feature is likely capped when max == p99 or min == p1 (same value repeated
    at the tail), indicating the data was artificially bounded.
    """
    rows = []
    for col in feature_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        p1 = float(s.quantile(0.01))
        p99 = float(s.quantile(0.99))
        mn = float(s.min())
        mx = float(s.max())
        rows.append({
            "feature": col,
            "min": mn,
            "p1": p1,
            "p99": p99,
            "max": mx,
            "upper_capped": abs(mx - p99) < 1e-6 and mx > 0,
            "lower_capped": abs(mn - p1) < 1e-6 and mn != 0,
            "has_negatives": mn < 0,
        })
    return pd.DataFrame(rows)


def missingness_block_analysis(df: pd.DataFrame, feature_cols: list[str]) -> Dict:
    """
    Identify structural missingness blocks — groups of columns that are
    missing together (same row pattern).
    """
    mask = df[feature_cols].isna()
    # Create a per-row missingness fingerprint
    fingerprints: Dict[tuple, list] = {}
    for col in feature_cols:
        fp = tuple(mask[col].tolist())
        fingerprints[col] = fp

    groups: Dict[str, list] = {}
    visited = set()
    for c1 in feature_cols:
        if c1 in visited:
            continue
        group = [c1]
        visited.add(c1)
        for c2 in feature_cols:
            if c2 not in visited and fingerprints[c1] == fingerprints[c2]:
                group.append(c2)
                visited.add(c2)
        n_missing = int(df[c1].isna().sum())
        key = f"block_{n_missing}missing"
        groups[key] = group

    return dict(sorted(groups.items(), key=lambda x: -int(x[0].split("_")[1].replace("missing", ""))))


# ---------------------------------------------------------------------------
# Phase 2 helpers
# ---------------------------------------------------------------------------

def classify_feature_type(s: pd.Series) -> str:
    """Classify a feature's encoding type based on its distribution."""
    vals = s.dropna()
    if vals.empty:
        return "empty"
    unique = sorted(vals.unique().tolist())
    n_unique = len(unique)
    if n_unique <= 2:
        return "binary"
    if n_unique <= 10 and all(float(v) == int(float(v)) for v in unique):
        return "small_ordinal"
    # Check if range is very narrow (bounded continuous)
    rng = float(vals.max() - vals.min())
    if rng < 200 and n_unique > 10:
        return "bounded_continuous"
    # Heavy-tailed monetary check: skewness > 2
    try:
        skew = float(stats.skew(vals))
    except Exception:
        skew = 0.0
    if skew > 2 or abs(float(vals.max())) > 1000:
        return "heavy_tailed_monetary"
    return "continuous"


def univariate_stats(s: pd.Series) -> Dict:
    """Compute comprehensive univariate statistics for a single column."""
    vals = s.dropna()
    n = len(s)
    n_present = len(vals)
    n_missing = n - n_present
    n_zeros = int((vals == 0).sum()) if n_present > 0 else 0

    if n_present == 0:
        return {"n": n, "n_present": 0, "n_missing": n, "n_zeros": 0}

    pcts = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    quantiles = {f"p{p}": float(np.percentile(vals, p)) for p in pcts}

    try:
        skewness = float(stats.skew(vals))
        kurtosis = float(stats.kurtosis(vals))
    except Exception:
        skewness = kurtosis = float("nan")

    return {
        "n": n,
        "n_present": n_present,
        "n_missing": n_missing,
        "missing_pct": round(n_missing / n * 100, 4),
        "n_zeros": n_zeros,
        "zero_pct_of_present": round(n_zeros / n_present * 100, 4) if n_present else None,
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "skewness": skewness,
        "kurtosis": kurtosis,
        **quantiles,
        "n_unique": int(vals.nunique()),
        "feature_type": classify_feature_type(s),
    }


def plot_feature(
    col: str,
    s: pd.Series,
    st: Dict,
    description: str = "",
    pnl_role: str = "",
    save_path: Path | None = None,
) -> None:
    """
    Create a 3-panel diagnostic plot for one feature:
    - Top-left:  linear-scale histogram with KDE
    - Top-right: log-scale histogram (where meaningful)
    - Bottom:    box of key stats as text
    """
    vals = s.dropna()
    fig = plt.figure(figsize=(13, 5))
    fig.suptitle(
        f"{col}  —  {description}  |  P&L role: {pnl_role or 'n/a'}  |  type: {st['feature_type']}",
        fontsize=11, fontweight="bold", y=1.01,
    )
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Linear histogram
    if len(vals) > 0:
        ax1.hist(vals, bins=80, color="#1565C0", alpha=0.75, edgecolor="none")
        ax1.axvline(st["p50"], color="tomato", linewidth=1.5, label=f"median={st['p50']:.2f}")
        ax1.axvline(st["mean"], color="orange", linewidth=1.5, linestyle="--", label=f"mean={st['mean']:.2f}")
        ax1.set_title("Distribution (linear scale)", fontsize=9)
        ax1.set_xlabel(col, fontsize=8)
        ax1.set_ylabel("Count", fontsize=8)
        ax1.legend(fontsize=7)
        ax1.tick_params(labelsize=7)

    # Log histogram (only if data spans enough orders of magnitude)
    log_meaningful = vals.min() >= 0 and vals.max() > 0 and (vals.max() / max(vals[vals > 0].min(), 1e-9)) > 10
    if log_meaningful and len(vals) > 0:
        positive = vals[vals > 0]
        ax2.hist(np.log10(positive + 1e-9), bins=80, color="#2E7D32", alpha=0.75, edgecolor="none")
        ax2.set_title("Distribution (log10 scale, positives only)", fontsize=9)
        ax2.set_xlabel(f"log10({col}+ε)", fontsize=8)
        ax2.set_ylabel("Count", fontsize=8)
        ax2.tick_params(labelsize=7)
    else:
        # ECDF instead
        sorted_vals = np.sort(vals)
        ecdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
        ax2.plot(sorted_vals, ecdf, color="#2E7D32", linewidth=1.2)
        ax2.set_title("ECDF", fontsize=9)
        ax2.set_xlabel(col, fontsize=8)
        ax2.set_ylabel("Cumulative fraction", fontsize=8)
        ax2.tick_params(labelsize=7)

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_missingness_matrix(df: pd.DataFrame, feature_cols: list[str], save_path: Path) -> None:
    """Binary missingness heatmap sorted by column-level missingness."""
    cols_sorted = sorted(feature_cols, key=lambda c: df[c].isna().mean(), reverse=True)
    mat = df[cols_sorted].isna().astype(int)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.imshow(mat.values.T, aspect="auto", cmap="RdYlGn_r", interpolation="nearest")
    ax.set_yticks(range(len(cols_sorted)))
    ax.set_yticklabels(cols_sorted, fontsize=8)
    ax.set_xticks([])
    ax.set_xlabel("Cardmembers (500K)", fontsize=9)
    ax.set_title("Missingness matrix — red = missing, green = present\n(columns sorted by missing %)", fontsize=10)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, feature_cols: list[str], save_path: Path) -> None:
    """Spearman rank-correlation heatmap."""
    sub = df[feature_cols].copy()
    corr = sub.rank(method="average", na_option="keep").corr(method="pearson")  # pearson of ranks = spearman approx

    fig, ax = plt.subplots(figsize=(14, 12))
    import matplotlib.colors as mcolors
    cmap = plt.cm.RdBu_r
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(feature_cols)))
    ax.set_yticks(range(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=90, fontsize=8)
    ax.set_yticklabels(feature_cols, fontsize=8)
    # Annotate cells
    for i in range(len(feature_cols)):
        for j in range(len(feature_cols)):
            v = corr.values[i, j]
            if abs(v) > 0.2 and not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                        color="black" if abs(v) < 0.7 else "white")
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    ax.set_title("Spearman rank-correlation matrix (f1–f23)", fontsize=11)
    plt.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
