"""
Phase 2: Univariate Analysis
=============================
Produces:
  reports/plots/p2_<feature>.png   — per-feature diagnostic plots (2-panel)
  reports/plots/p2_missingness.png — missingness matrix
  reports/plots/p2_correlation.png — Spearman correlation heatmap
  reports/univariate_report.md     — full write-up with stats tables

Run with:
    source .venv/bin/activate
    python scripts/phase2_univariate.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.load import load_data, FEATURE_META, FEATURE_COLS, CATEGORY_MAP, PNL_ROLE_MAP
from src.eda import (
    univariate_stats,
    plot_feature,
    plot_missingness_matrix,
    plot_correlation_heatmap,
    PLOTS_DIR,
    REPORTS_DIR,
)

REPORTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)


# Human-readable notes per feature derived from product brief + data analysis
FEATURE_NOTES = {
    "f1":  "Median=0 (53% zeros) → majority don't revolve. Revolver subset is heavy-tailed. Interest income driver — but must be risk-adjusted (f11/f3).",
    "f2":  "Binary flag. 17.4% of customers made ≥1 cancellation call. Strong churn/servicing cost signal.",
    "f3":  "Binary flag. 10.9% have collection-related cancellation calls. Strong adverse risk signal — should carry heavy negative weight.",
    "f4":  "51.4% missing (no rewards activity). When present, heavy-tailed up to ~697K pts. Outstanding rewards liability — represents future cost to Amex.",
    "f5":  "Total spend. Fairly capped (max ≈13,596). Note: f5 ≠ sum(f6–f10) — likely different time window or different spend universe.",
    "f6":  "Airlines spend. 23% missing as a block with f7–f10. Highest mean of category spends. 5x rewards category — net of rewards, high airline spend is costly.",
    "f7":  "Other spend. Can be negative (returns/adjustments). Largest absolute values; may represent non-premium spend channels.",
    "f8":  "Entertainment spend. 31% zero among non-missing. Moderate lifestyle signal.",
    "f9":  "Lodging spend. 37% zero. 5x rewards category — same caveat as f6 re: rewards cost.",
    "f10": "Dining spend. Relatively lower zero-rate (9.6%). Lifestyle engagement proxy.",
    "f11": "Risk score. Bounded 0–0.326. 33% are exactly 0 (best risk). Higher = more risky. Negatively correlated with f2 (but positively with f3). Key cost multiplier.",
    "f12": "Website logins. Max 116. Right-skewed. Engagement proxy — customers who log in are more likely to use card benefits, check statements, redeem points.",
    "f13": "Lounge access. Capped at 3. 73% never used lounge. Each lounge visit has a direct cost to Amex (typically $30-50/pp). Cost signal.",
    "f14": "Airline credits used. Capped at 200. 67% zero. When used, represents direct credit cost. However, also correlates with high-value travel spend.",
    "f15": "Cab benefit usage (months). Capped at 11. ~33% zero. Monthly recurring cost.",
    "f16": "Entertainment credit amount. Bounded tightly 8.88–64.40. No zeros. Likely discretised/grouped values. Moderate recurring cost.",
    "f17": "Total lend line. 58% missing (no lending). When present, ranges 1K–63.8K. Higher = more credit capacity = deeper relationship.",
    "f18": "Consumer lend line. 62% missing. Similar to f17 but consumer-specific. High correlation with f17 expected.",
    "f19": "Supplementary accounts. 1–4, nearly complete (0.004% missing). Median=2. More supplementary accounts = more household spend on card.",
    "f20": "Active charge cards. 1–2, nearly complete. 80% have exactly 1. Simple binary relationship-depth signal.",
    "f21": "Rewards redeemed. 51.4% missing (same block as f4). Among present, 43% are zero — have balance but haven't redeemed. Redeemed = cost incurred.",
    "f22": "Emails opened (6m). 19% missing. Capped at 15. Engagement/retention proxy. Missing likely means opted-out or no email record.",
    "f23": "Emails clicked (6m). 88% missing — very sparse. Capped at 3. Only meaningful when present; otherwise strong 'no digital engagement' signal.",
}


def run() -> None:
    print("=" * 60)
    print("PHASE 2 — Univariate Analysis")
    print("=" * 60)

    print("\n[1/4] Loading data …")
    df = load_data(use_cache=True)
    n = len(df)

    # ------------------------------------------------------------------ per-feature stats
    print("\n[2/4] Computing univariate stats for all 23 features …")
    all_stats = {}
    for feat in FEATURE_COLS:
        st = univariate_stats(df[feat])
        all_stats[feat] = st

    # ------------------------------------------------------------------ plots per feature
    print("\n[3/4] Generating per-feature plots …")
    for feat in FEATURE_COLS:
        st = all_stats[feat]
        desc = FEATURE_META[feat]["desc"]
        role = PNL_ROLE_MAP[feat]
        save_path = PLOTS_DIR / f"p2_{feat}.png"
        plot_feature(feat, df[feat], st, description=desc, pnl_role=role, save_path=save_path)
        print(f"  ✓ {feat}: {save_path.name}")

    # ------------------------------------------------------------------ missingness matrix
    print("\n  Generating missingness matrix plot …")
    plot_missingness_matrix(df, FEATURE_COLS, PLOTS_DIR / "p2_missingness.png")
    print("  ✓ p2_missingness.png")

    # ------------------------------------------------------------------ correlation heatmap
    print("  Generating Spearman correlation heatmap …")
    plot_correlation_heatmap(df, FEATURE_COLS, PLOTS_DIR / "p2_correlation.png")
    print("  ✓ p2_correlation.png")

    # ------------------------------------------------------------------ write report
    print("\n[4/4] Writing reports/univariate_report.md …")
    lines = []
    lines.append("# Phase 2: Univariate Analysis Report\n\n")
    lines.append("**Generated by:** `scripts/phase2_univariate.py`  \n")
    lines.append(f"**Dataset rows:** {n:,}  |  **Feature columns:** {len(FEATURE_COLS)}\n\n")
    lines.append("> Plots saved in `reports/plots/` with prefix `p2_`.  \n")
    lines.append("> Stats below use pairwise-complete observations (NaNs excluded per feature).\n\n")
    lines.append("---\n\n")

    # Summary table
    lines.append("## Summary Statistics Table\n\n")
    lines.append("| Feature | Description | P&L | Type | Missing % | Zero % | Median | Mean | P95 | Max | Skew |\n")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|\n")
    for feat in FEATURE_COLS:
        st = all_stats[feat]
        desc = FEATURE_META[feat]["desc"]
        role = PNL_ROLE_MAP[feat] or "—"
        missing_pct = f"{st['missing_pct']:.1f}%"
        zero_pct = f"{st.get('zero_pct_of_present', 0) or 0:.1f}%"
        med = f"{st['p50']:.3g}" if "p50" in st else "—"
        mean = f"{st['mean']:.3g}" if "mean" in st else "—"
        p95 = f"{st['p95']:.3g}" if "p95" in st else "—"
        mx = f"{st['p100']:.3g}" if "p100" in st else "—"
        skew = f"{st.get('skewness', 0):.2f}" if "skewness" in st else "—"
        lines.append(f"| `{feat}` | {desc} | {role} | {st['feature_type']} | {missing_pct} | {zero_pct} | {med} | {mean} | {p95} | {mx} | {skew} |\n")
    lines.append("\n---\n\n")

    # Categorical breakdown
    cats = {}
    for feat in FEATURE_COLS:
        cat = CATEGORY_MAP[feat]
        cats.setdefault(cat, []).append(feat)

    lines.append("## Feature Type Classification\n\n")
    type_groups = {}
    for feat in FEATURE_COLS:
        ft = all_stats[feat]["feature_type"]
        type_groups.setdefault(ft, []).append(feat)
    for ft, feats in sorted(type_groups.items()):
        lines.append(f"- **{ft}**: {feats}\n")
    lines.append("\n---\n\n")

    # Per-feature detail blocks
    lines.append("## Per-Feature Detail\n\n")
    for feat in FEATURE_COLS:
        st = all_stats[feat]
        desc = FEATURE_META[feat]["desc"]
        cat = CATEGORY_MAP[feat]
        role = PNL_ROLE_MAP[feat] or "n/a"
        note = FEATURE_NOTES.get(feat, "")
        lines.append(f"### `{feat}` — {desc}\n\n")
        lines.append(f"**Category:** {cat}  |  **P&L Role:** {role}  |  **Type:** {st['feature_type']}\n\n")
        lines.append(f"![{feat} plot](plots/p2_{feat}.png)\n\n")
        lines.append("| Statistic | Value |\n|---|---|\n")
        stat_rows = [
            ("N present", f"{st['n_present']:,}"),
            ("N missing", f"{st['n_missing']:,}"),
            ("Missing %", f"{st['missing_pct']:.2f}%"),
            ("N zeros (of present)", f"{st.get('n_zeros', 0):,}"),
            ("Zero % (of present)", f"{st.get('zero_pct_of_present', 0):.2f}%"),
            ("Min (p0)", f"{st.get('p0', 'n/a'):.4g}" if st.get("p0") is not None else "n/a"),
            ("P1", f"{st.get('p1', 'n/a'):.4g}" if st.get("p1") is not None else "n/a"),
            ("P5", f"{st.get('p5', 'n/a'):.4g}" if st.get("p5") is not None else "n/a"),
            ("P10", f"{st.get('p10', 'n/a'):.4g}" if st.get("p10") is not None else "n/a"),
            ("P25", f"{st.get('p25', 'n/a'):.4g}" if st.get("p25") is not None else "n/a"),
            ("Median (P50)", f"{st.get('p50', 'n/a'):.4g}" if st.get("p50") is not None else "n/a"),
            ("Mean", f"{st.get('mean', 'n/a'):.4g}" if st.get("mean") is not None else "n/a"),
            ("P75", f"{st.get('p75', 'n/a'):.4g}" if st.get("p75") is not None else "n/a"),
            ("P90", f"{st.get('p90', 'n/a'):.4g}" if st.get("p90") is not None else "n/a"),
            ("P95", f"{st.get('p95', 'n/a'):.4g}" if st.get("p95") is not None else "n/a"),
            ("P99", f"{st.get('p99', 'n/a'):.4g}" if st.get("p99") is not None else "n/a"),
            ("Max (P100)", f"{st.get('p100', 'n/a'):.4g}" if st.get("p100") is not None else "n/a"),
            ("Std dev", f"{st.get('std', 'n/a'):.4g}" if st.get("std") is not None else "n/a"),
            ("Skewness", f"{st.get('skewness', 'n/a'):.3f}" if st.get("skewness") is not None else "n/a"),
            ("Kurtosis", f"{st.get('kurtosis', 'n/a'):.3f}" if st.get("kurtosis") is not None else "n/a"),
            ("Unique values", f"{st.get('n_unique', 'n/a'):,}" if st.get("n_unique") is not None else "n/a"),
        ]
        for stat, val in stat_rows:
            lines.append(f"| {stat} | {val} |\n")
        lines.append("\n")
        if note:
            lines.append(f"**Analysis note:** {note}\n\n")
        lines.append("---\n\n")

    # Key findings
    lines.append("## Key Findings\n\n")

    # Most missing
    by_missing = sorted(FEATURE_COLS, key=lambda f: all_stats[f]["missing_pct"], reverse=True)
    lines.append("### Most missing features (top 5)\n\n")
    for feat in by_missing[:5]:
        st = all_stats[feat]
        lines.append(f"- `{feat}` ({FEATURE_META[feat]['desc']}): **{st['missing_pct']:.1f}%** missing\n")
    lines.append("\n")

    # Most zero-inflated
    by_zero = sorted(
        [f for f in FEATURE_COLS if all_stats[f].get("zero_pct_of_present") is not None],
        key=lambda f: all_stats[f]["zero_pct_of_present"],
        reverse=True,
    )
    lines.append("### Most zero-inflated features (top 5, among present rows)\n\n")
    for feat in by_zero[:5]:
        st = all_stats[feat]
        lines.append(f"- `{feat}` ({FEATURE_META[feat]['desc']}): **{st['zero_pct_of_present']:.1f}%** zeros\n")
    lines.append("\n")

    # Most skewed
    by_skew = sorted(
        [f for f in FEATURE_COLS if all_stats[f].get("skewness") is not None],
        key=lambda f: abs(all_stats[f]["skewness"]),
        reverse=True,
    )
    lines.append("### Most skewed features (top 5 by |skewness|)\n\n")
    for feat in by_skew[:5]:
        st = all_stats[feat]
        lines.append(f"- `{feat}` ({FEATURE_META[feat]['desc']}): skewness = **{st['skewness']:.2f}**\n")
    lines.append("\n")

    lines.append("### Structural observations\n\n")
    lines.append("- `f1` (revolve balance): 53% zeros — bimodal between revolvers and non-revolvers.\n")
    lines.append("- `f2`, `f3`: binary indicators. Combined, they cover distinct risk dimensions — `f3` (collections) is far more severe.\n")
    lines.append("- `f13` capped at 3, `f14` at 200, `f15` at 11, `f20` at 2: benefit and card count fields are heavily bounded.\n")
    lines.append("- `f16`: near-constant (most values cluster at ~63.1 or ~64.4) — looks like a few discrete tier values.\n")
    lines.append("- `f5` ≠ `f6+f7+f8+f9+f10`: total spend and category spend are from **different measurement windows or universes**. Both are valid but must not be combined naively.\n")
    lines.append("- `f7` (Other Spend) has negative values — returns/credits. Should be handled before using in profitability scoring.\n\n")

    lines.append("### Plots reference\n\n")
    lines.append("| Plot | Description |\n|---|---|\n")
    lines.append("| `p2_<feature>.png` | Per-feature: linear histogram + log histogram or ECDF |\n")
    lines.append("| `p2_missingness.png` | Missingness matrix across all 23 features |\n")
    lines.append("| `p2_correlation.png` | Spearman rank-correlation heatmap (f1–f23) |\n\n")

    (REPORTS_DIR / "univariate_report.md").write_text("".join(lines), encoding="utf-8")
    print("  ✓ Written: reports/univariate_report.md")
    print("\nPhase 2 complete.\n")
    print(f"Plots in:   {PLOTS_DIR}")
    print(f"Report in:  {REPORTS_DIR / 'univariate_report.md'}")


if __name__ == "__main__":
    run()
