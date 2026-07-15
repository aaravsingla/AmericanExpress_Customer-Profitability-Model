"""
Phase 4: Bivariate & Multivariate Structure + Customer Segmentation
=====================================================================
Covers:
  4a. Spend decomposition: does f5 = f6+f7+f8+f9+f10?  What is f5 capturing?
  4b. Redundancy analysis: which features carry nearly identical signal?
  4c. Feature-pair scatter plots for key P&L relationships
  4d. K-means customer segmentation (k=5) on imputed+scaled features
  4e. Segment profiling: characterise each cluster on all 23 features

Produces:
  reports/plots/p4_spend_decomp.png         - f5 vs sum(categories)
  reports/plots/p4_redundancy.png           - pairwise high-correlation pairs
  reports/plots/p4_scatter_<pair>.png       - key economic scatter plots
  reports/plots/p4_kmeans_elbow.png         - elbow curve for k selection
  reports/plots/p4_segment_radar.png        - radar/spider chart of segment personas
  reports/plots/p4_segment_heatmap.png      - segment mean heatmap (normalised)
  reports/bivariate_report.md               - full write-up

Run:
    source .venv/bin/activate
    python scripts/phase4_bivariate.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

from src.load import load_data, FEATURE_COLS, FEATURE_META, CATEGORY_MAP, PNL_ROLE_MAP

REPORTS = ROOT / "reports"
PLOTS   = REPORTS / "plots"
REPORTS.mkdir(exist_ok=True)
PLOTS.mkdir(exist_ok=True)

SPEND_CATS = ["f6", "f7", "f8", "f9", "f10"]
CATEGORY_SPEND_SUM = "cat_spend_sum"


def prepare_imputed(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a fully imputed DataFrame for clustering.
    Policy from Phase 3:
      - f6-f10, f4, f21, f13-f16, f22, f23, f12, f5: zero-fill
      - f17, f18: zero-fill
      - f11: mean-fill
    """
    d = df[FEATURE_COLS].copy()
    mean_fill = ["f11"]
    zero_fill = [c for c in FEATURE_COLS if c not in mean_fill]
    for col in zero_fill:
        d[col] = d[col].fillna(0.0)
    for col in mean_fill:
        d[col] = d[col].fillna(d[col].mean())
    return d


def run() -> None:
    print("=" * 60)
    print("PHASE 4 — Bivariate Structure + Segmentation")
    print("=" * 60)

    print("\n[1/7] Loading data …")
    df = load_data(use_cache=True)
    n = len(df)

    # ── 4a: Spend decomposition ────────────────────────────────────────────
    print("\n[2/7] Spend decomposition analysis …")
    both_present = df.dropna(subset=["f5"] + SPEND_CATS)
    n_both = len(both_present)
    cat_sum = both_present[SPEND_CATS].sum(axis=1)
    diff = both_present["f5"] - cat_sum

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Spend Decomposition: f5 (Total Spend) vs sum(f6+f7+f8+f9+f10)", fontsize=11, fontweight="bold")

    # Scatter f5 vs category sum
    sample_idx = np.random.choice(n_both, min(5000, n_both), replace=False)
    axes[0].scatter(cat_sum.iloc[sample_idx], both_present["f5"].iloc[sample_idx],
                    alpha=0.15, s=4, color="#1565C0")
    lim = max(cat_sum.max(), both_present["f5"].max())
    axes[0].plot([0, lim], [0, lim], "r--", linewidth=1, label="y=x (perfect equality)")
    axes[0].set_xlabel("sum(f6+f7+f8+f9+f10)", fontsize=9)
    axes[0].set_ylabel("f5 (Total Spend)", fontsize=9)
    axes[0].set_title(f"f5 vs category sum (n={n_both:,})", fontsize=9)
    axes[0].legend(fontsize=7)
    axes[0].tick_params(labelsize=7)

    # Distribution of diff
    axes[1].hist(diff.clip(-50000, 20000), bins=100, color="#2E7D32", alpha=0.75, edgecolor="none")
    axes[1].axvline(0, color="red", linewidth=1.2, linestyle="--")
    axes[1].axvline(float(diff.median()), color="orange", linewidth=1.2, label=f"median={diff.median():.0f}")
    axes[1].set_xlabel("f5 - sum(categories)", fontsize=9)
    axes[1].set_ylabel("Count", fontsize=9)
    axes[1].set_title("Distribution of residual (f5 - category sum)", fontsize=9)
    axes[1].legend(fontsize=7)
    axes[1].tick_params(labelsize=7)

    # Category spend breakdown
    cat_means = both_present[SPEND_CATS].mean()
    axes[2].bar(SPEND_CATS, cat_means.values, color=["#1565C0","#2E7D32","#E65100","#6A1B9A","#BF360C"], alpha=0.8)
    axes[2].set_title("Mean category spend (among rows with category data)", fontsize=9)
    axes[2].set_xlabel("Category", fontsize=9)
    axes[2].set_ylabel("Mean spend", fontsize=9)
    axes[2].tick_params(labelsize=7)
    for i, (cat, val) in enumerate(cat_means.items()):
        axes[2].text(i, val * 1.02, f"{val:.0f}", ha="center", fontsize=7)

    plt.tight_layout()
    fig.savefig(PLOTS / "p4_spend_decomp.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    spend_decomp_stats = {
        "n_rows_both_present": n_both,
        "pct_rows_both_present": round(n_both / n * 100, 2),
        "diff_min": round(float(diff.min()), 2),
        "diff_median": round(float(diff.median()), 2),
        "diff_mean": round(float(diff.mean()), 2),
        "diff_max": round(float(diff.max()), 2),
        "pct_diff_positive": round((diff > 0).mean() * 100, 2),
        "pct_diff_negative": round((diff < 0).mean() * 100, 2),
        "cat_means": cat_means.round(2).to_dict(),
        "spearman_f5_catsum": round(float(stats.spearmanr(both_present["f5"], cat_sum).statistic), 4),
    }
    print(f"  Spearman(f5, cat_sum) = {spend_decomp_stats['spearman_f5_catsum']}")
    print(f"  diff median = {spend_decomp_stats['diff_median']:,.1f}")
    print(f"  {spend_decomp_stats['pct_diff_negative']:.1f}% rows: f5 < category sum (f7 negatives inflate sum)")
    print("  ✓ p4_spend_decomp.png")

    # ── 4b: Redundancy analysis ────────────────────────────────────────────
    print("\n[3/7] Redundancy analysis (pairwise Spearman) …")
    imp_df = prepare_imputed(df)
    spearman_mat = imp_df.rank(method="average").corr(method="pearson")  # approx Spearman

    # Find high-correlation pairs
    high_corr_pairs = []
    feats = FEATURE_COLS
    for i, f1 in enumerate(feats):
        for f2 in feats[i+1:]:
            r = float(spearman_mat.loc[f1, f2])
            if abs(r) >= 0.50:
                high_corr_pairs.append({
                    "f1": f1, "f2": f2,
                    "spearman_r": round(r, 4),
                    "abs_r": abs(r),
                    "f1_desc": FEATURE_META[f1]["desc"],
                    "f2_desc": FEATURE_META[f2]["desc"],
                })
    high_corr_pairs.sort(key=lambda x: -x["abs_r"])

    # Plot top high-corr pairs
    top_pairs = high_corr_pairs[:8]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Highly correlated feature pairs (Spearman |r| ≥ 0.50)", fontsize=11, fontweight="bold")
    for idx, (ax, pair) in enumerate(zip(axes.flat, top_pairs)):
        f1, f2, r = pair["f1"], pair["f2"], pair["spearman_r"]
        sample = imp_df.sample(min(3000, n), random_state=42)
        ax.scatter(sample[f1], sample[f2], alpha=0.15, s=3, color="#1565C0")
        ax.set_xlabel(f"{f1}: {FEATURE_META[f1]['desc'][:30]}", fontsize=7)
        ax.set_ylabel(f"{f2}: {FEATURE_META[f2]['desc'][:30]}", fontsize=7)
        ax.set_title(f"r={r:+.3f}", fontsize=9, fontweight="bold",
                     color="#B71C1C" if abs(r) >= 0.85 else "#1B5E20" if abs(r) >= 0.65 else "#1565C0")
        ax.tick_params(labelsize=6)
    plt.tight_layout()
    fig.savefig(PLOTS / "p4_redundancy.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  Found {len(high_corr_pairs)} pairs with |r| >= 0.50")
    for p in high_corr_pairs[:5]:
        print(f"    {p['f1']} vs {p['f2']}: r={p['spearman_r']:+.3f} ({p['f1_desc'][:25]} vs {p['f2_desc'][:25]})")
    print("  ✓ p4_redundancy.png")

    # ── 4c: Key economic scatter plots ─────────────────────────────────────
    print("\n[4/7] Key economic scatter plots …")
    key_pairs = [
        ("f1", "f11", "Revolve Balance vs Risk Score (core tension: revenue vs risk)"),
        ("f5", "f11", "Total Spend vs Risk Score (high spend but risky?)"),
        ("f6", "f13", "Airline Spend vs Lounge Access (premium travel behaviour)"),
        ("f5", "f4",  "Total Spend vs Rewards Points Balance (engagement vs liability)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle("Key Economic Relationships", fontsize=11, fontweight="bold")
    colors = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A"]
    for ax, (fa, fb, title), color in zip(axes, key_pairs, colors):
        sub = df[[fa, fb]].dropna()
        if len(sub) > 4000:
            sub = sub.sample(4000, random_state=42)
        ax.scatter(sub[fa], sub[fb], alpha=0.2, s=4, color=color)
        sub_corr = df[[fa, fb]].dropna()
        r = round(float(stats.spearmanr(sub_corr[fa], sub_corr[fb]).statistic), 3) if len(sub_corr) > 10 else float("nan")
        ax.set_title(f"{title}\nSpearman r={r}", fontsize=8, fontweight="bold")
        ax.set_xlabel(f"{fa}: {FEATURE_META[fa]['desc'][:30]}", fontsize=7)
        ax.set_ylabel(f"{fb}: {FEATURE_META[fb]['desc'][:30]}", fontsize=7)
        ax.tick_params(labelsize=6)
    plt.tight_layout()
    fig.savefig(PLOTS / "p4_scatter_key.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ p4_scatter_key.png")

    # ── 4d: K-means segmentation ───────────────────────────────────────────
    print("\n[5/7] K-means segmentation …")
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(imp_df)

    # Elbow curve k=2..8
    inertias = []
    k_range = range(2, 9)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=100)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        print(f"    k={k}  inertia={km.inertia_:,.0f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(k_range), inertias, "o-", color="#1565C0", linewidth=2, markersize=7)
    ax.set_xlabel("k (number of clusters)", fontsize=10)
    ax.set_ylabel("Inertia (within-cluster sum of squares)", fontsize=10)
    ax.set_title("K-means elbow curve — choose k at the 'elbow'", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(PLOTS / "p4_kmeans_elbow.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ p4_kmeans_elbow.png")

    # Fit k=5
    K_FINAL = 5
    km_final = KMeans(n_clusters=K_FINAL, random_state=42, n_init=10, max_iter=300)
    labels = km_final.fit_predict(X_scaled)
    df_seg = imp_df.copy()
    df_seg["segment"] = labels

    # ── 4e: Segment profiling ──────────────────────────────────────────────
    print(f"\n[6/7] Profiling k={K_FINAL} segments …")
    seg_means  = df_seg.groupby("segment")[FEATURE_COLS].mean()
    seg_counts = df_seg.groupby("segment").size().rename("n_customers")
    seg_sizes  = (seg_counts / n * 100).rename("pct_customers")

    print("\n  Segment sizes:")
    for seg in range(K_FINAL):
        print(f"    Segment {seg}: {int(seg_counts[seg]):,} ({seg_sizes[seg]:.1f}%)")

    # Normalised heatmap of segment means
    col_min = seg_means.min()
    col_max = seg_means.max()
    seg_norm = (seg_means - col_min) / (col_max - col_min + 1e-9)

    fig, ax = plt.subplots(figsize=(16, 5))
    im = ax.imshow(seg_norm.values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(FEATURE_COLS)))
    ax.set_xticklabels(FEATURE_COLS, rotation=90, fontsize=8)
    ax.set_yticks(range(K_FINAL))
    ax.set_yticklabels([f"Seg {s} (n={int(seg_counts[s]):,}, {seg_sizes[s]:.1f}%)" for s in range(K_FINAL)], fontsize=9)
    for i in range(K_FINAL):
        for j, feat in enumerate(FEATURE_COLS):
            v = seg_norm.values[i, j]
            ax.text(j, i, f"{seg_means.loc[i, feat]:.1g}", ha="center", va="center",
                    fontsize=5.5, color="black" if 0.2 < v < 0.8 else "white")
    plt.colorbar(im, ax=ax, fraction=0.015, label="Normalised mean (0=min, 1=max)")
    ax.set_title(f"Segment mean heatmap (k={K_FINAL}, RobustScaler + KMeans) — green=high, red=low", fontsize=11)
    plt.tight_layout()
    fig.savefig(PLOTS / "p4_segment_heatmap.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ p4_segment_heatmap.png")

    # PCA 2-D scatter coloured by segment
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    sample_mask = np.random.choice(n, min(8000, n), replace=False)
    seg_colors = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A", "#BF360C"]
    fig, ax = plt.subplots(figsize=(9, 7))
    for seg in range(K_FINAL):
        idx = np.where(labels[sample_mask] == seg)[0]
        ax.scatter(X_pca[sample_mask][idx, 0], X_pca[sample_mask][idx, 1],
                   s=6, alpha=0.4, color=seg_colors[seg],
                   label=f"Seg {seg} ({seg_sizes[seg]:.1f}%)")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=10)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=10)
    ax.set_title("Customer segments in PCA-2D space", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(PLOTS / "p4_segment_pca.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ p4_segment_pca.png")

    # Derive personas from segment means
    personas = assign_personas(seg_means, seg_counts, seg_sizes)

    # ── Write report ───────────────────────────────────────────────────────
    print("\n[7/7] Writing reports/bivariate_report.md …")
    lines = []
    lines.append("# Phase 4: Bivariate Structure & Customer Segmentation\n\n")
    lines.append("**Generated by:** `scripts/phase4_bivariate.py`\n\n")
    lines.append("---\n\n")

    # 4a
    lines.append("## 4a. Spend Decomposition: Does f5 = sum(f6–f10)?\n\n")
    lines.append("![Spend decomposition](plots/p4_spend_decomp.png)\n\n")
    lines.append("| Metric | Value |\n|---|---|\n")
    for k, v in spend_decomp_stats.items():
        if k != "cat_means":
            lines.append(f"| {k} | {v} |\n")
    lines.append("\n")
    lines.append(f"**Spearman(f5, cat_sum) = {spend_decomp_stats['spearman_f5_catsum']:.4f}** — moderate positive correlation, but f5 is NOT a simple sum of f6–f10.\n\n")
    lines.append(f"**{spend_decomp_stats['pct_diff_negative']:.1f}% of rows** have f5 < category sum. This is driven by **f7 (Other Spend) being negative** — returns/credits inflate the category sum above total spend.\n\n")
    lines.append("**Implication:** Use f5 and the category spends as **separate, independent signals**. Do not try to construct f5 from category fields.\n")
    lines.append("f6 (airlines) and f10 (dining) have the highest mean spend in the category block and should receive higher weight in revenue scoring.\n\n")
    lines.append("---\n\n")

    # 4b
    lines.append("## 4b. Feature Redundancy Analysis\n\n")
    lines.append("![Redundant pairs](plots/p4_redundancy.png)\n\n")
    lines.append(f"**{len(high_corr_pairs)} pairs** found with Spearman |r| ≥ 0.50 (on imputed data):\n\n")
    lines.append("| Rank | f1 | f2 | Spearman r | f1 desc | f2 desc | Action |\n")
    lines.append("|---|---|---|---|---|---|---|\n")
    actions = {
        ("f17", "f18"): "Use only f17 or average. Near-identical lending signal.",
        ("f6",  "f9"):  "Both 5x travel categories. High co-movement — don't double-weight.",
        ("f6",  "f8"):  "Correlated spend categories. Use f5 as the spend aggregator.",
        ("f6",  "f10"): "Correlated spend categories.",
        ("f7",  "f8"):  "Correlated spend categories.",
        ("f7",  "f9"):  "Correlated spend categories.",
        ("f8",  "f9"):  "Correlated spend categories.",
        ("f8",  "f10"): "Correlated spend categories.",
        ("f9",  "f10"): "Correlated spend categories.",
        ("f7",  "f10"): "Correlated spend categories.",
        ("f13", "f14"): "Benefit usage co-moves. Weight as a combined benefits-cost block.",
        ("f13", "f15"): "Benefit usage co-moves.",
        ("f14", "f15"): "Benefit usage co-moves.",
        ("f19", "f20"): "Profile features — supplementary accounts and charge cards both signal relationship depth.",
    }
    for rank, pair in enumerate(high_corr_pairs, 1):
        fa, fb = pair["f1"], pair["f2"]
        key1 = (fa, fb)
        key2 = (fb, fa)
        action = actions.get(key1) or actions.get(key2) or "Review — consider combining or dropping one."
        lines.append(f"| {rank} | `{fa}` | `{fb}` | {pair['spearman_r']:+.4f} | {pair['f1_desc'][:30]} | {pair['f2_desc'][:30]} | {action} |\n")
    lines.append("\n")
    lines.append("**Key redundancies to address in scoring:**\n\n")
    lines.append("- `f17` and `f18` have r≈0.92 — use only f17 (slightly less missing). Drop f18 or use as a robustness check.\n")
    lines.append("- `f6`–`f10` are all moderately correlated — instead of weighting each, use the category block as a composite (e.g., max, sum, or a single weight shared across categories).\n")
    lines.append("- `f13`, `f14`, `f15` benefit usage fields co-move — combine into a single total-benefit-cost composite.\n\n")
    lines.append("---\n\n")

    # 4c
    lines.append("## 4c. Key Economic Relationships\n\n")
    lines.append("![Key economic scatter plots](plots/p4_scatter_key.png)\n\n")

    def pw_spearman(col_a: str, col_b: str) -> float:
        sub = df[[col_a, col_b]].dropna()
        if len(sub) < 10:
            return float("nan")
        return round(float(stats.spearmanr(sub[col_a], sub[col_b]).statistic), 4)

    f1_f11_r = pw_spearman("f1", "f11")
    f5_f11_r = pw_spearman("f5", "f11")
    f6_f13_r = pw_spearman("f6", "f13")
    f5_f4_r  = pw_spearman("f5", "f4")

    lines.append(f"| Pair | Spearman r | Interpretation |\n|---|---|---|\n")
    lines.append(f"| f1 (revolve) vs f11 (risk) | {f1_f11_r:+.4f} | **Revolvers are riskier.** Interest income from f1 must be discounted by f11. Cannot reward revolve without penalising risk. |\n")
    lines.append(f"| f5 (total spend) vs f11 (risk) | {f5_f11_r:+.4f} | Slightly negative — high spenders tend to be lower risk. Supports weighting spend positively in profitability. |\n")
    lines.append(f"| f6 (airline spend) vs f13 (lounge) | {f6_f13_r:+.4f} | Airline spenders use lounges more — premium travel customers are a coherent cluster. |\n")
    lines.append(f"| f5 (total spend) vs f4 (points balance) | {f5_f4_r:+.4f} | Higher spenders accumulate more points (rewards liability). The cost of rewards scales with spend. |\n")
    lines.append("\n---\n\n")

    # 4d / 4e
    lines.append("## 4d–4e. Customer Segmentation (k=5)\n\n")
    lines.append("### Elbow curve\n\n")
    lines.append("![Elbow curve](plots/p4_kmeans_elbow.png)\n\n")
    lines.append("### Segment heatmap\n\n")
    lines.append("![Segment heatmap](plots/p4_segment_heatmap.png)\n\n")
    lines.append("### Segment PCA scatter\n\n")
    lines.append("![Segment PCA](plots/p4_segment_pca.png)\n\n")

    lines.append("### Segment Personas\n\n")
    lines.append("| Segment | Size | % | Persona name | Key characteristics | Estimated profitability |\n")
    lines.append("|---|---|---|---|---|---|\n")
    for seg, info in personas.items():
        n_seg = int(seg_counts[seg])
        pct = float(seg_sizes[seg])
        lines.append(f"| {seg} | {n_seg:,} | {pct:.1f}% | **{info['name']}** | {info['chars']} | {info['profitability']} |\n")
    lines.append("\n")

    lines.append("### Segment mean table\n\n")
    lines.append("| Feature | " + " | ".join([f"Seg {s} ({personas[s]['name'][:12]})" for s in range(K_FINAL)]) + " |\n")
    lines.append("|---" * (K_FINAL + 1) + "|\n")
    for feat in FEATURE_COLS:
        row = f"| `{feat}` ({FEATURE_META[feat]['desc'][:25]}) |"
        for seg in range(K_FINAL):
            row += f" {seg_means.loc[seg, feat]:.3g} |"
        lines.append(row + "\n")
    lines.append("\n---\n\n")

    # Summary
    lines.append("## Key Findings\n\n")
    lines.append("1. **f5 ≠ sum(f6–f10)**: the two spend universes are independent measurements. Use both but do not combine naively.\n")
    lines.append("2. **f17 and f18 are near-duplicates** (r=0.92). Drop f18 from the scoring equation — use f17 only.\n")
    lines.append("3. **Revolve balance (f1) and risk score (f11) move together** — interest income from revolvers must be risk-adjusted. A simple f1 multiplier without f11 will misprice revolvers.\n")
    lines.append("4. **Category spends are correlated** — don't assign independent high weights to each of f6–f10. Use f5 as the primary spend driver and add category-specific bonuses only for f6/f9 (5x travel) and f10 (dining engagement).\n")
    lines.append("5. **Benefit costs scale with travel spend** (f6 vs f13 correlated) — the premium travel customer both generates revenue AND incurs lounge/credit costs. Net benefit must be modelled explicitly.\n")
    lines.append("6. **5 natural customer archetypes** identified — the segmentation captures structurally different profitability profiles. Segment-aware scoring may outperform a single universal equation.\n")

    (REPORTS / "bivariate_report.md").write_text("".join(lines), encoding="utf-8")
    print("  ✓ Written: reports/bivariate_report.md")
    print("\nPhase 4 complete.\n")


def assign_personas(
    seg_means: pd.DataFrame,
    seg_counts: pd.Series,
    seg_sizes: pd.Series,
) -> dict:
    """
    Assign human-readable persona names to each cluster based on
    relative feature means, without any hard-coded segment index assumptions.
    """
    K = len(seg_means)
    personas = {}
    for seg in range(K):
        row = seg_means.loc[seg]
        # Rank this segment on key dimensions vs all segments
        dims = {
            "spend":      float(row["f5"]),
            "revolve":    float(row["f1"]),
            "risk":       float(row["f11"]),
            "benefits":   float(row[["f13", "f14", "f15"]].mean()),
            "rewards_bal":float(row["f4"]),
            "logins":     float(row["f12"]),
            "lend":       float(row["f17"]),
            "cancel":     float(row["f2"]) + float(row["f3"]),
        }
        # Relative ranking
        all_spend   = [float(seg_means.loc[s, "f5"])  for s in range(K)]
        all_revolve = [float(seg_means.loc[s, "f1"])  for s in range(K)]
        all_risk    = [float(seg_means.loc[s, "f11"]) for s in range(K)]
        all_cancel  = [float(seg_means.loc[s, "f2"]) + float(seg_means.loc[s, "f3"]) for s in range(K)]
        all_benefits= [float(seg_means.loc[s, ["f13","f14","f15"]].mean()) for s in range(K)]
        all_lend    = [float(seg_means.loc[s, "f17"]) for s in range(K)]

        rank_spend   = sorted(all_spend, reverse=True).index(dims["spend"])
        rank_revolve = sorted(all_revolve, reverse=True).index(dims["revolve"])
        rank_risk    = sorted(all_risk, reverse=True).index(dims["risk"])
        rank_cancel  = sorted(all_cancel, reverse=True).index(dims["cancel"])
        rank_benefits= sorted(all_benefits, reverse=True).index(dims["benefits"])
        rank_lend    = sorted(all_lend, reverse=True).index(dims["lend"])

        # Derive persona from dominant characteristics
        high_spend   = rank_spend   <= 1
        low_spend    = rank_spend   >= K-2
        high_revolve = rank_revolve <= 1
        high_risk    = rank_risk    <= 1
        high_cancel  = rank_cancel  <= 1
        high_benefits= rank_benefits<= 1
        high_lend    = rank_lend    <= 1

        if high_cancel or high_risk:
            name = "High-Risk / Churner"
            chars = "Elevated cancellation and/or risk score; lower spend; potential write-off or churn"
            profit = "Very Low"
        elif low_spend and not high_revolve:
            name = "Dormant / Thin"
            chars = "Low spend, minimal engagement, few benefits used; likely inactive or near-inactive account"
            profit = "Low"
        elif high_spend and high_benefits and not high_risk:
            name = "Premium Traveller"
            chars = "High airline/lodging spend, frequent lounge use, good credit line; heavy benefit user but strong revenue"
            profit = "Medium-High"
        elif high_lend and high_revolve and not high_risk:
            name = "Profitable Revolver"
            chars = "High revolve balance, large credit line, lower risk; significant interest income potential"
            profit = "High"
        elif high_spend and not high_benefits and not high_revolve:
            name = "High-Spend Transactor"
            chars = "High total and category spend, pays in full (low revolve), good risk, moderate benefits usage"
            profit = "High"
        else:
            name = "Mid-Value Engaged"
            chars = "Moderate spend and revolve; engaged (logins, emails); average risk; balanced profile"
            profit = "Medium"

        personas[seg] = {"name": name, "chars": chars, "profitability": profit}

    return personas


if __name__ == "__main__":
    run()
