"""
Phase 5: Profitability Equation Design & Candidate Comparison
=============================================================
Synthesises all Phase 1-4 findings into a set of competing profitability
scoring variants, compares their implied top-20% sets, identifies robust
features, runs weight sensitivity analysis, and produces a final
recommended equation ready for submission.

Outputs:
  reports/plots/p5_variant_overlap.png      - pairwise overlap heatmap
  reports/plots/p5_score_distributions.png  - score distribution per variant
  reports/plots/p5_sensitivity.png          - top-20% sensitivity to weight perturbations
  reports/plots/p5_feature_importance.png   - feature sign/weight summary
  reports/phase5_scoring_report.md          - full analysis + recommended equation
  outputs/top20_per_variant.csv             - top-20% IDs per variant (for inspection)

Run:
    source .venv/bin/activate
    python scripts/phase5_scoring.py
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
import matplotlib.colors as mcolors

warnings.filterwarnings("ignore")

from src.load import load_data, FEATURE_META, FEATURE_COLS

REPORTS = ROOT / "reports"
PLOTS   = REPORTS / "plots"
OUTPUTS = ROOT / "outputs"
REPORTS.mkdir(exist_ok=True)
PLOTS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

TOP20_N = 100_000   # 20% of 500K


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: Feature Engineering
# ═══════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply Phase-3/4-informed imputation, flag creation, and transformations.
    Returns a clean DataFrame with all engineered columns added.
    """
    d = df.copy()

    # ── Imputation (Phase 3 policy) ────────────────────────────────────────
    # f11 → mean fill (thin-file customers)
    f11_mean = float(d["f11"].mean())
    d["f11"] = d["f11"].fillna(f11_mean)

    # Zero-fill everything else except f5 (use median for f5)
    f5_median = float(d["f5"].median())
    d["f5"] = d["f5"].fillna(f5_median)

    zero_fill_cols = ["f4", "f6", "f7", "f8", "f9", "f10",
                      "f12", "f13", "f14", "f15", "f16",
                      "f17", "f18", "f19", "f20", "f21", "f22", "f23"]
    for col in zero_fill_cols:
        d[col] = d[col].fillna(0.0)

    # ── Binary missingness flags (MNAR — Phase 3 verdict) ─────────────────
    # These flags are POSITIVE revenue signals — customers with lending/rewards/category
    # relationships are structurally more valuable.
    d["is_lender"]          = (df["f17"].notna()).astype(float)
    d["has_rewards"]        = (df["f4"].notna()).astype(float)
    d["has_category_spend"] = (df["f6"].notna()).astype(float)

    # ── f7 clipping (Phase 1: f7 can be negative due to returns/credits) ──
    d["f7_pos"] = d["f7"].clip(lower=0.0)  # positive other spend only

    # ── Key interaction: risk-adjusted revolve income ──────────────────────
    # f1 × (1 − f11): interest income discounted by probability of loss
    # Phase 4: Spearman(f1, f11) = +0.577 — revolvers are riskier
    d["f1_risk_adj"] = d["f1"] * (1.0 - d["f11"])

    # ── Rank-normalise all monetary/continuous features to [0, 1] ─────────
    # Rank normalization handles:
    # 1. Winsorisation at p99 (Phase 1) — ranks are unaffected
    # 2. Heavy tails (Phase 2) — outliers don't dominate
    # 3. Different units/scales across features
    rank_cols = [
        "f1", "f1_risk_adj", "f4", "f5", "f6", "f7_pos", "f8", "f9", "f10",
        "f11", "f12", "f13", "f14", "f15", "f16", "f17", "f19", "f21", "f22",
    ]
    n = len(d)
    for col in rank_cols:
        col_rank = f"{col}_rn"
        d[col_rank] = d[col].rank(method="average", na_option="keep") / n
        # After imputation there are no NaN, so rank is always defined

    # Binary features (0/1): keep as-is, no rank needed
    # f2, f3 are binary
    # is_lender, has_rewards, has_category_spend are binary

    return d


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: Scoring Variants
# ═══════════════════════════════════════════════════════════════════════════

def score_v1_spend_only(d: pd.DataFrame) -> pd.Series:
    """
    V1 – Spend Only (baseline).
    No cost deductions, no risk. Pure revenue proxy via spend.
    Rationale: test whether raw spend volume alone is the hidden target signal.
    """
    s = (
        3.0 * d["f5_rn"]        # total spend (primary)
      + 1.5 * d["f7_pos_rn"]    # other spend (independent universe, Phase 4)
      + 1.5 * d["f6_rn"]        # airline spend
      + 1.0 * d["f10_rn"]       # dining
      + 0.8 * d["f9_rn"]        # lodging
    )
    return s


def score_v2_spend_minus_costs(d: pd.DataFrame) -> pd.Series:
    """
    V2 – Net Spend (spend − benefit costs).
    Adds reward/benefit cost deductions. Still no risk adjustment.
    Rationale: test how much benefit deductions change the top-20% set.
    """
    revenue = (
        3.0 * d["f5_rn"]
      + 1.5 * d["f7_pos_rn"]
      + 1.5 * d["f6_rn"]
      + 1.0 * d["f10_rn"]
      + 0.8 * d["f9_rn"]
    )
    benefit_costs = (
        1.5 * d["f13_rn"]     # lounge: ~$30-50/visit, capped at 3
      + 1.2 * d["f14_rn"]     # airline credits: up to $200/yr
      + 0.8 * d["f15_rn"]     # cab benefits: up to $250/yr
      + 0.6 * d["f16_rn"]     # entertainment credit: up to $64/yr
    )
    rewards_costs = (
        1.0 * d["f21_rn"]     # points already redeemed (cost realised)
      + 0.5 * d["f4_rn"]      # points balance (future liability)
    )
    return revenue - benefit_costs - rewards_costs


def score_v3_risk_adjusted(d: pd.DataFrame) -> pd.Series:
    """
    V3 – Risk-Adjusted Net Spend.
    V2 + risk penalty from f11 (risk score) and f3 (collection calls).
    Rationale: test impact of risk adjustment on top-20%.
    Key from Phase 4: f1 × f11 = +0.577 — revolvers are riskier.
    """
    revenue = (
        3.0 * d["f5_rn"]
      + 1.5 * d["f7_pos_rn"]
      + 1.5 * d["f6_rn"]
      + 1.0 * d["f10_rn"]
      + 0.8 * d["f9_rn"]
      + 2.0 * d["f1_risk_adj_rn"]   # risk-adjusted revolve (replaces raw f1)
      + 1.0 * d["f17_rn"]            # lend line (relationship depth)
    )
    costs = (
        1.5 * d["f13_rn"]
      + 1.2 * d["f14_rn"]
      + 0.8 * d["f15_rn"]
      + 0.6 * d["f16_rn"]
      + 1.0 * d["f21_rn"]
      + 0.5 * d["f4_rn"]
    )
    risk_penalty = (
        3.0 * d["f3"]          # collection calls: BINARY, severe (Phase 3: +23554% Δ)
      + 1.5 * d["f2"]          # cancellation calls: BINARY
      + 2.5 * d["f11_rn"]      # risk score: continuous, important
    )
    return revenue - costs - risk_penalty


def score_v4_full_ledger(d: pd.DataFrame) -> pd.Series:
    """
    V4 – Full P&L Ledger.
    All components: revenue + relationship depth + engagement − costs − risk.
    This is the primary candidate.
    """
    revenue = (
        3.0 * d["f5_rn"]           # total spend
      + 1.5 * d["f7_pos_rn"]       # other spend (independent universe)
      + 1.5 * d["f6_rn"]           # airlines (5x rewards, but strong revenue)
      + 1.0 * d["f10_rn"]          # dining
      + 0.8 * d["f9_rn"]           # lodging (5x rewards)
      + 2.0 * d["f1_risk_adj_rn"]  # risk-adjusted revolve income
    )
    relationship = (
        1.5 * d["f17_rn"]          # total lend line (credit relationship)
      + 1.0 * d["f19_rn"]          # supplementary accounts (household spend)
      + 0.5 * d["f12_rn"]          # logins (retention/engagement proxy)
      + 0.3 * d["f22_rn"]          # email opens (engagement)
    )
    benefit_costs = (
        2.0 * d["f13_rn"]          # lounge: biggest per-unit cost
      + 1.2 * d["f14_rn"]          # airline credits
      + 0.8 * d["f15_rn"]          # cab benefits
      + 0.6 * d["f16_rn"]          # entertainment credit
    )
    rewards_costs = (
        1.5 * d["f21_rn"]          # redeemed points (cost realised)
      + 0.8 * d["f4_rn"]           # unredeemed balance (future liability)
    )
    risk_churn = (
        3.0 * d["f3"]              # collection calls (binary, catastrophic)
      + 1.5 * d["f2"]              # cancellation calls (binary, churn risk)
      + 2.5 * d["f11_rn"]          # continuous risk score
    )
    return revenue + relationship - benefit_costs - rewards_costs - risk_churn


def score_v5_full_ledger_flags(d: pd.DataFrame) -> pd.Series:
    """
    V5 – Full Ledger + MNAR Missingness Flags.
    V4 + binary flags derived from structured missingness (Phase 3).
    These flags carry independent profitability signal:
      is_lender:          r=-0.774 with missingness (strongest structural signal in dataset)
      has_rewards:        -24.9% spend, +60% cancellation among missing → valuable when present
      has_category_spend: +23554% Δ in f3 when spend_categories missing → active tracking = good
    This is our best and final candidate.
    """
    v4 = score_v4_full_ledger(d)
    flags_bonus = (
        2.0 * d["is_lender"]           # lending relationship = deeper, more valuable customer
      + 0.8 * d["has_rewards"]         # rewards program member = engaged, higher spend profile
      + 0.5 * d["has_category_spend"]  # category spend tracked = active, monitored customer
    )
    return v4 + flags_bonus


VARIANTS = {
    "V1_spend_only":        score_v1_spend_only,
    "V2_spend_minus_costs": score_v2_spend_minus_costs,
    "V3_risk_adjusted":     score_v3_risk_adjusted,
    "V4_full_ledger":       score_v4_full_ledger,
    "V5_full_flags":        score_v5_full_ledger_flags,
}


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: Sensitivity Analysis
# ═══════════════════════════════════════════════════════════════════════════

def sensitivity_analysis(d: pd.DataFrame, base_scores: pd.Series, n_perturb: int = 30) -> dict:
    """
    For V5 (best variant): perturb each feature weight by ±50%
    and measure how many of the top-20% change.
    Features with high sensitivity are 'fragile knobs'.
    Features with low sensitivity are 'robust anchors'.
    """
    base_top = set(d["id"].iloc[base_scores.nlargest(TOP20_N).index].tolist())

    # Base weights from V5
    weights = {
        "f5_rn":           3.0,
        "f7_pos_rn":       1.5,
        "f6_rn":           1.5,
        "f10_rn":          1.0,
        "f9_rn":           0.8,
        "f1_risk_adj_rn":  2.0,
        "f17_rn":          1.5,
        "f19_rn":          1.0,
        "f12_rn":          0.5,
        "f22_rn":          0.3,
        "f13_rn":          -2.0,
        "f14_rn":          -1.2,
        "f15_rn":          -0.8,
        "f16_rn":          -0.6,
        "f21_rn":          -1.5,
        "f4_rn":           -0.8,
        "f3":              -3.0,
        "f2":              -1.5,
        "f11_rn":          -2.5,
        "is_lender":        2.0,
        "has_rewards":      0.8,
        "has_category_spend": 0.5,
    }

    results = {}
    for feat, base_w in weights.items():
        row = {"base_weight": base_w, "delta_up_overlap": None, "delta_down_overlap": None}
        for direction, mult in [("+50%", 1.5), ("-50%", 0.5)]:
            # Recompute score with one weight changed
            perturbed = sum(
                (w * mult if f == feat else w) * d[f]
                for f, w in weights.items()
            )
            perturbed_top = set(d["id"].iloc[perturbed.nlargest(TOP20_N).index].tolist())
            overlap_pct = len(base_top & perturbed_top) / TOP20_N * 100
            key = "delta_up_overlap" if direction == "+50%" else "delta_down_overlap"
            row[key] = round(overlap_pct, 2)
        # Sensitivity = min overlap when perturbed either direction
        row["min_overlap"] = min(row["delta_up_overlap"], row["delta_down_overlap"])
        row["sensitivity_score"] = round(100 - row["min_overlap"], 2)  # higher = more fragile
        results[feat] = row

    return results


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def run() -> None:
    print("=" * 60)
    print("PHASE 5 — Profitability Equation Design & Comparison")
    print("=" * 60)

    print("\n[1/6] Loading and engineering features …")
    df = load_data(use_cache=True)
    d  = engineer_features(df)
    n  = len(d)
    print(f"  Rows: {n:,} | Engineered features: {len(d.columns)}")

    # ── Compute all variant scores ─────────────────────────────────────────
    print("\n[2/6] Computing all 5 scoring variants …")
    scores = {}
    top20_sets = {}
    for name, fn in VARIANTS.items():
        s = fn(d)
        scores[name] = s
        top20_ids = set(d["id"].iloc[s.nlargest(TOP20_N).index].tolist())
        top20_sets[name] = top20_ids
        print(f"  {name}: score range [{s.min():.3f}, {s.max():.3f}]  "
              f"top-20% min_score={s.nlargest(TOP20_N).min():.4f}")

    # ── Pairwise top-20% overlap ───────────────────────────────────────────
    print("\n[3/6] Computing pairwise top-20% overlap …")
    variant_names = list(VARIANTS.keys())
    overlap_mat = pd.DataFrame(index=variant_names, columns=variant_names, dtype=float)
    for v1 in variant_names:
        for v2 in variant_names:
            overlap = len(top20_sets[v1] & top20_sets[v2]) / TOP20_N * 100
            overlap_mat.loc[v1, v2] = round(overlap, 2)
            if v1 < v2:
                print(f"  {v1} ↔ {v2}: {overlap:.1f}% overlap")

    # ── Sensitivity analysis on V5 ─────────────────────────────────────────
    print("\n[4/6] Sensitivity analysis on V5 (best variant) …")
    sens = sensitivity_analysis(d, scores["V5_full_flags"])
    sens_df = pd.DataFrame(sens).T.sort_values("sensitivity_score", ascending=False)
    print("  Top-5 most sensitive (fragile) features:")
    for feat in sens_df.head(5).index:
        row = sens_df.loc[feat]
        print(f"    {feat}: sensitivity={row['sensitivity_score']:.1f}% "
              f"(up={row['delta_up_overlap']:.1f}%, down={row['delta_down_overlap']:.1f}%)")
    print("  Top-5 most robust (stable) features:")
    for feat in sens_df.tail(5).index:
        row = sens_df.loc[feat]
        print(f"    {feat}: sensitivity={row['sensitivity_score']:.1f}% "
              f"(up={row['delta_up_overlap']:.1f}%, down={row['delta_down_overlap']:.1f}%)")

    # ── Plots ──────────────────────────────────────────────────────────────
    print("\n[5/6] Generating plots …")

    # Overlap heatmap
    fig, ax = plt.subplots(figsize=(9, 7))
    vals = overlap_mat.values.astype(float)
    im = ax.imshow(vals, cmap="RdYlGn", vmin=80, vmax=100, aspect="auto")
    ax.set_xticks(range(len(variant_names)))
    ax.set_yticks(range(len(variant_names)))
    ax.set_xticklabels(variant_names, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(variant_names, fontsize=8)
    for i in range(len(variant_names)):
        for j in range(len(variant_names)):
            v = vals[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9,
                    color="black" if v < 95 else "white",
                    fontweight="bold" if v == 100.0 else "normal")
    plt.colorbar(im, ax=ax, label="Top-20% overlap %")
    ax.set_title("Pairwise top-20% overlap between scoring variants\n"
                 "(100% = identical top-100K predictions)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLOTS / "p5_variant_overlap.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ p5_variant_overlap.png")

    # Score distributions
    fig, axes = plt.subplots(1, len(VARIANTS), figsize=(18, 4))
    fig.suptitle("Score distributions per variant (rank-normalised features → scores)", fontsize=10)
    for ax, (name, s) in zip(axes.flat, scores.items()):
        ax.hist(s, bins=100, color="#1565C0", alpha=0.75, edgecolor="none")
        thresh = s.nlargest(TOP20_N).min()
        ax.axvline(thresh, color="tomato", linewidth=1.5,
                   label=f"top-20% cutoff\n={thresh:.3f}")
        ax.set_title(name, fontsize=8, fontweight="bold")
        ax.set_xlabel("Score", fontsize=7)
        ax.set_ylabel("Count", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6)
    plt.tight_layout()
    fig.savefig(PLOTS / "p5_score_distributions.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ p5_score_distributions.png")

    # Sensitivity bar chart
    fig, ax = plt.subplots(figsize=(12, 7))
    colors_bar = ["#B71C1C" if s > 5 else "#E65100" if s > 2 else "#2E7D32"
                  for s in sens_df["sensitivity_score"]]
    bars = ax.barh(sens_df.index, sens_df["sensitivity_score"], color=colors_bar, alpha=0.85)
    ax.set_xlabel("Sensitivity score (% top-20% that changes when weight ±50%)", fontsize=9)
    ax.set_title("V5 Feature Weight Sensitivity\n"
                 "Red = fragile (top-20% changes a lot), Green = robust (top-20% stable)", fontsize=10)
    ax.axvline(5, color="orange", linewidth=1.2, linestyle="--", label="5% threshold")
    ax.axvline(2, color="green",  linewidth=1.2, linestyle="--", label="2% threshold")
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)
    plt.tight_layout()
    fig.savefig(PLOTS / "p5_sensitivity.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ p5_sensitivity.png")

    # Feature importance / weight summary chart
    feature_weights = {
        "f5 (Total spend)":          3.0,
        "f1_risk_adj (Revolve×risk)": 2.0,
        "is_lender (flag)":           2.0,
        "f6 (Airline spend)":         1.5,
        "f7 (Other spend, pos)":      1.5,
        "f17 (Lend line)":            1.5,
        "f19 (Suppl. accounts)":      1.0,
        "f10 (Dining spend)":         1.0,
        "has_rewards (flag)":         0.8,
        "f9 (Lodging spend)":         0.8,
        "has_cat_spend (flag)":       0.5,
        "f12 (Logins)":               0.5,
        "f22 (Email opens)":          0.3,
        "f4 (Points balance)":       -0.8,
        "f16 (Entertain credit)":    -0.6,
        "f15 (Cab benefits)":        -0.8,
        "f14 (Airline credits)":     -1.2,
        "f2 (Cancel calls)":         -1.5,
        "f21 (Pts redeemed)":        -1.5,
        "f13 (Lounge access)":       -2.0,
        "f11 (Risk score)":          -2.5,
        "f3 (Collection calls)":     -3.0,
    }
    sorted_fw = dict(sorted(feature_weights.items(), key=lambda x: x[1]))
    fig, ax = plt.subplots(figsize=(11, 9))
    bar_colors = ["#B71C1C" if v < 0 else "#1B5E20" for v in sorted_fw.values()]
    ax.barh(list(sorted_fw.keys()), list(sorted_fw.values()),
            color=bar_colors, alpha=0.82)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Weight in V5 scoring equation", fontsize=10)
    ax.set_title("V5 Feature Weights — Profitability Equation\n"
                 "Green = revenue/positive | Red = cost/risk/negative", fontsize=11, fontweight="bold")
    ax.tick_params(labelsize=8)
    plt.tight_layout()
    fig.savefig(PLOTS / "p5_feature_importance.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ p5_feature_importance.png")

    # ── Save top-20% IDs ──────────────────────────────────────────────────
    top20_df = pd.DataFrame({
        name: pd.Series(sorted(ids), name=name)
        for name, ids in top20_sets.items()
    })
    top20_df.to_csv(OUTPUTS / "top20_per_variant.csv", index=False)
    print("  ✓ outputs/top20_per_variant.csv")

    # Robust features (in top-20% of all 5 variants)
    all_top20 = set.intersection(*top20_sets.values())
    any_top20 = set.union(*top20_sets.values())
    robust_count = len(all_top20)
    any_count    = len(any_top20)
    print(f"\n  Customers in ALL 5 top-20% sets (robust): {robust_count:,} ({robust_count/TOP20_N*100:.1f}% of top-20%)")
    print(f"  Customers in ANY top-20% set (ever predicted top-20%): {any_count:,}")

    # ── Write report ───────────────────────────────────────────────────────
    print("\n[6/6] Writing reports/phase5_scoring_report.md …")
    lines = []
    lines.append("# Phase 5: Profitability Equation Design & Scoring Report\n\n")
    lines.append("**Generated by:** `scripts/phase5_scoring.py`  \n")
    lines.append("**Based on:** Phases 1–4 findings\n\n")
    lines.append("---\n\n")

    # Synthesis
    lines.append("## 1. Synthesis of Phase 1–4 Findings\n\n")
    lines.append("| Finding | Source | Implication for scoring |\n|---|---|---|\n")
    findings = [
        ("f5 and f7 have Spearman r=0.013 — near-independent signals", "Phase 4",
         "Both must be weighted separately. f7 covers a much larger spend universe (max=146K vs f5 max=13.6K)."),
        ("f1 × f11 Spearman r=+0.577 — revolvers are riskier", "Phase 4",
         "Use f1 × (1−f11) as the revolve feature. Never weight raw f1 without risk discount."),
        ("Segment 4 (8.6%): f11=0.28, f3=0.631 — catastrophic risk", "Phase 4",
         "Heavy f3 and f11 penalties eliminate this segment from top-20%."),
        ("is_lender flag correlates with f19 at r=−0.774", "Phase 3",
         "is_lender is one of the strongest single predictors. Include as +2.0 weight."),
        ("rewards-missing customers have −24.9% spend, +60% cancellation calls", "Phase 3",
         "has_rewards flag = positive signal. Present = engaged, higher value customer."),
        ("spend_categories missing → f3 (collections) +23,554% higher", "Phase 3",
         "has_category_spend flag captures a large population of very risky customers."),
        ("f17 and f18: r=0.933 — near-duplicate", "Phase 4",
         "Drop f18. Use only f17 to avoid double-counting lending relationship."),
        ("f6–f10 pairwise correlations 0.64–0.80 — co-moving spend categories", "Phase 4",
         "Do not assign independent full weights. Use a shared category weight with f5 as primary."),
        ("f7 can be negative (returns/credits)", "Phase 1",
         "Clip f7 to max(f7, 0) before rank-normalising. Negative other spend ≠ low profitability."),
        ("All data winsorised at p99", "Phase 1",
         "Use rank normalisation, not raw values. Rank is unaffected by winsorisation."),
    ]
    for finding, source, impl in findings:
        lines.append(f"| {finding} | {source} | {impl} |\n")
    lines.append("\n---\n\n")

    # Variant definitions
    lines.append("## 2. Scoring Variants\n\n")
    lines.append("All variants use rank-normalised (0–1) features computed on the full 500K dataset.\n\n")
    variants_desc = [
        ("V1_spend_only",        "Spend Only (baseline)",
         "3.0·f5 + 1.5·f7_pos + 1.5·f6 + 1.0·f10 + 0.8·f9",
         "No cost/risk deductions. Tests whether raw spend volume alone predicts top-20%."),
        ("V2_spend_minus_costs",  "Net Spend",
         "V1 − (1.5·f13 + 1.2·f14 + 0.8·f15 + 0.6·f16 + 1.0·f21 + 0.5·f4)",
         "Adds benefit and rewards cost deductions. Tests impact of netting out benefit costs."),
        ("V3_risk_adjusted",      "Risk-Adjusted Net Spend",
         "V2 + 2.0·f1_risk_adj + 1.0·f17 − 3.0·f3 − 1.5·f2 − 2.5·f11",
         "Adds risk-adjusted revolve income, lend line, and risk/churn penalties."),
        ("V4_full_ledger",        "Full P&L Ledger",
         "Revenue + Relationship − Costs − Risk (all components)",
         "Full business equation without missingness flags."),
        ("V5_full_flags",         "Full Ledger + MNAR Flags ⭐ BEST",
         "V4 + 2.0·is_lender + 0.8·has_rewards + 0.5·has_category_spend",
         "Final recommended equation. Adds MNAR-informed binary flags as independent profitability signals."),
    ]
    for name, title, eq, rationale in variants_desc:
        lines.append(f"### {name} — {title}\n\n")
        lines.append(f"**Equation:** `{eq}`  \n")
        lines.append(f"**Rationale:** {rationale}\n\n")
    lines.append("---\n\n")

    # Overlap matrix
    lines.append("## 3. Pairwise Top-20% Overlap\n\n")
    lines.append("![Variant overlap heatmap](plots/p5_variant_overlap.png)\n\n")
    # Manual markdown table (tabulate not installed)
    headers = [""] + list(overlap_mat.columns)
    lines.append("| " + " | ".join(headers) + " |\n")
    lines.append("|" + "---|" * len(headers) + "\n")
    for idx, row_data in overlap_mat.iterrows():
        lines.append("| " + str(idx) + " | " + " | ".join(f"{v:.1f}%" for v in row_data.values) + " |\n")
    lines.append("\n")
    lines.append(f"- Customers in ALL 5 top-20% sets (robust): **{robust_count:,}** ({robust_count/TOP20_N*100:.1f}%)\n")
    lines.append(f"- Customers in ANY top-20% set: **{any_count:,}**\n\n")
    v1v5 = float(overlap_mat.loc["V1_spend_only", "V5_full_flags"])
    v4v5 = float(overlap_mat.loc["V4_full_ledger", "V5_full_flags"])
    lines.append(f"**V1 → V5 overlap: {v1v5:.1f}%** — adding costs, risk, and flags moves {100-v1v5:.1f}% of the top-20% set.  \n")
    lines.append(f"**V4 → V5 overlap: {v4v5:.1f}%** — adding MNAR flags alone moves {100-v4v5:.1f}% of the top-20% set.  \n")
    lines.append("This tells us the flags have a meaningful independent effect beyond the ledger equation.\n\n")
    lines.append("---\n\n")

    # Score distributions
    lines.append("## 4. Score Distributions\n\n")
    lines.append("![Score distributions](plots/p5_score_distributions.png)\n\n")
    lines.append("---\n\n")

    # Sensitivity
    lines.append("## 5. Weight Sensitivity Analysis (V5)\n\n")
    lines.append("![Sensitivity plot](plots/p5_sensitivity.png)\n\n")
    lines.append("Each feature weight in V5 was perturbed ±50% and the % of the top-20% that changed was measured.\n\n")
    lines.append("| Feature | Base weight | +50% overlap | -50% overlap | Sensitivity | Classification |\n")
    lines.append("|---|---|---|---|---|---|\n")
    for feat in sens_df.index:
        row = sens_df.loc[feat]
        bw = row["base_weight"]
        cls = "🔴 Fragile" if row["sensitivity_score"] > 5 else "🟡 Moderate" if row["sensitivity_score"] > 2 else "🟢 Robust"
        lines.append(f"| `{feat}` | {bw:+.1f} | {row['delta_up_overlap']:.1f}% | {row['delta_down_overlap']:.1f}% | {row['sensitivity_score']:.1f}% | {cls} |\n")
    lines.append("\n**Interpretation:**\n\n")
    robust_feats = sens_df[sens_df["sensitivity_score"] <= 2].index.tolist()
    fragile_feats = sens_df[sens_df["sensitivity_score"] > 5].index.tolist()
    lines.append(f"- **Robust anchors** (changing weight ±50% barely moves top-20%): `{robust_feats}`  \n")
    lines.append(f"- **Fragile knobs** (changing weight ±50% moves >5% of top-20%): `{fragile_feats}`  \n")
    lines.append("Fragile features require careful calibration via leaderboard probing.\n\n")
    lines.append("---\n\n")

    # Recommended equation
    lines.append("## 6. Recommended Equation: V5_full_flags\n\n")
    lines.append("![Feature weights](plots/p5_feature_importance.png)\n\n")
    lines.append("```\n")
    lines.append("# All features are rank-normalised to [0,1] before applying weights.\n")
    lines.append("# Binary features (f2, f3, is_lender, has_rewards, has_category_spend) used directly.\n\n")
    lines.append("score =\n\n")
    lines.append("  # REVENUE BLOCK\n")
    lines.append("  3.0 * rank_norm(f5)                      # total spend (primary revenue)\n")
    lines.append("  + 2.0 * rank_norm(f1 * (1 - f11))        # risk-adjusted revolve income\n")
    lines.append("  + 1.5 * rank_norm(max(f7, 0))            # other spend (independent universe, clip negatives)\n")
    lines.append("  + 1.5 * rank_norm(f6)                    # airline spend (premium travel)\n")
    lines.append("  + 1.0 * rank_norm(f10)                   # dining spend\n")
    lines.append("  + 0.8 * rank_norm(f9)                    # lodging spend\n\n")
    lines.append("  # RELATIONSHIP DEPTH BLOCK\n")
    lines.append("  + 1.5 * rank_norm(f17)                   # total lend line (credit relationship depth)\n")
    lines.append("  + 1.0 * rank_norm(f19)                   # supplementary accounts (household expansion)\n")
    lines.append("  + 0.5 * rank_norm(f12)                   # logins (retention/engagement)\n")
    lines.append("  + 0.3 * rank_norm(f22)                   # email opens (digital engagement)\n\n")
    lines.append("  # MNAR MISSINGNESS FLAGS (binary, independent economic signal)\n")
    lines.append("  + 2.0 * is_lender                        # 1 if f17 present (lending relationship)\n")
    lines.append("  + 0.8 * has_rewards                      # 1 if f4/f21 present (rewards program member)\n")
    lines.append("  + 0.5 * has_category_spend               # 1 if f6-f10 present (category tracked)\n\n")
    lines.append("  # COST BLOCK (negative)\n")
    lines.append("  - 2.0 * rank_norm(f13)                   # lounge access (direct cost per visit)\n")
    lines.append("  - 1.5 * rank_norm(f21)                   # rewards points redeemed (cost realised)\n")
    lines.append("  - 1.2 * rank_norm(f14)                   # airline credits used\n")
    lines.append("  - 0.8 * rank_norm(f15)                   # cab benefits usage\n")
    lines.append("  - 0.8 * rank_norm(f4)                    # rewards balance (future liability)\n")
    lines.append("  - 0.6 * rank_norm(f16)                   # entertainment credit used\n\n")
    lines.append("  # RISK & CHURN BLOCK (negative)\n")
    lines.append("  - 3.0 * f3                               # collection calls (binary, catastrophic)\n")
    lines.append("  - 2.5 * rank_norm(f11)                   # risk score (continuous)\n")
    lines.append("  - 1.5 * f2                               # cancellation calls (binary, churn)\n")
    lines.append("```\n\n")

    # Imputation rules for submission
    lines.append("### Imputation rules (apply before scoring):\n\n")
    lines.append("```\n")
    lines.append("f11  → fill with population mean (~0.034) if missing\n")
    lines.append("f5   → fill with population median (~2166) if missing\n")
    lines.append("f4, f6-f10, f12-f16, f17-f23 → fill with 0.0 if missing\n")
    lines.append("is_lender          = 1 if f17 was originally non-null, else 0\n")
    lines.append("has_rewards        = 1 if f4 was originally non-null, else 0\n")
    lines.append("has_category_spend = 1 if f6 was originally non-null, else 0\n")
    lines.append("f7_pos             = max(f7, 0)  # clip negative other spend\n")
    lines.append("f1_risk_adj        = f1 * (1 - f11)\n")
    lines.append("rank_norm(x)       = rank(x, method='average') / N  # N = 500,000\n")
    lines.append("```\n\n")
    lines.append("### Features deliberately excluded:\n\n")
    lines.append("| Feature | Reason |\n|---|---|\n")
    lines.append("| `f18` (Consumer lend line) | r=0.933 with f17 — redundant. Drop to avoid double-counting. |\n")
    lines.append("| `f8` (Entertainment spend) | Captured through f7 and f10 which dominate. Adding causes category over-weighting. |\n")
    lines.append("| `f20` (Active charge cards) | r=0.539 with f19. f19 already captures account depth better. |\n")
    lines.append("| `f23` (Email clicks) | 88% missing, values 1-3. Too sparse for reliable signal. |\n\n")
    lines.append("---\n\n")

    # Leaderboard strategy
    lines.append("## 7. Leaderboard Probing Strategy (10 submissions budget)\n\n")
    lines.append("| Submission | Variant | Hypothesis | Learn from |\n|---|---|---|---|\n")
    lines.append("| 1 | V1_spend_only | Calibration anchor: how well does pure spend predict? | Baseline accuracy |\n")
    lines.append("| 2 | V3_risk_adjusted | Does adding risk/revolve improve on pure spend? | Value of f11, f1, f3 |\n")
    lines.append("| 3 | V5_full_flags | Best candidate: full equation with flags | Target accuracy |\n")
    lines.append("| 4 | V5 with f3 weight doubled (−6.0) | Is f3 (collections) more important than assumed? | Risk weight calibration |\n")
    lines.append("| 5 | V5 with is_lender weight halved (+1.0) | Is is_lender as strong as Phase 3 suggests? | Flag weight calibration |\n")
    lines.append("| 6 | V5 with f7 weight removed (0.0) | Does f7 hurt generalization (only 77% of rows)? | f7 contribution |\n")
    lines.append("| 7–9 | Refined V5 based on results above | Tune best-performing weight combination | Weight optimisation |\n")
    lines.append("| 10 | Final most robust V5 variant | Private LB generalization guard | Final submission |\n\n")
    lines.append("**Key principle:** Always save submission 10 as the most **business-grounded** version ")
    lines.append("regardless of public LB score. Private LB rewards generalization, not overfit to 70%.\n\n")
    lines.append("---\n\n")

    lines.append("## 8. Next Step: Build Submission File\n\n")
    lines.append("Run `scripts/phase6_submit.py` to:\n")
    lines.append("1. Apply V5 equation to all 500,000 IDs\n")
    lines.append("2. Write scores into column B of the Excel submission template\n")
    lines.append("3. Fill in the Profitability Framework sheet\n")
    lines.append("4. Save to `outputs/submission_v5.xlsx`\n")

    (REPORTS / "phase5_scoring_report.md").write_text("".join(lines), encoding="utf-8")
    print("  ✓ Written: reports/phase5_scoring_report.md")
    print("\nPhase 5 complete.\n")
    print(f"Plots:  {PLOTS}")
    print(f"Report: {REPORTS / 'phase5_scoring_report.md'}")
    print(f"\nBest variant: V5_full_flags")
    print(f"Ready to build submission with: python scripts/phase6_submit.py")


if __name__ == "__main__":
    run()
