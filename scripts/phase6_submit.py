"""
Phase 6: Build Submission File
==============================
Takes the V5_full_flags scoring equation (designed in Phase 5) and produces a
ready-to-upload submission at outputs/submission_v5.xlsx.

What this script does:
  1. Loads raw data and engineers all Phase-5 features.
  2. Computes V5_full_flags scores for all 500,000 customers.
  3. Opens the official template  data/campus_challenge_r1_submission_template.xlsx
  4. Writes scores into column B of the Predictions sheet (preserving IDs in column A).
  5. Fills in every row of the Profitability Framework sheet with explanations.
  6. Saves to  outputs/submission_v5.xlsx

Run:
    source .venv/bin/activate
    python scripts/phase6_submit.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import warnings
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Alignment

warnings.filterwarnings("ignore")

from src.load import load_data

TEMPLATE = ROOT / "data" / "campus_challenge_r1_submission_template.xlsx"
OUTPUT   = ROOT / "outputs" / "2026_File1_CreditExpress.xlsx"
(ROOT / "outputs").mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# Feature engineering  (identical to Phase 5 — copied here for portability)
# ═══════════════════════════════════════════════════════════════════════════

def engineer_and_score(df: pd.DataFrame) -> pd.Series:
    """Apply Phase-5 imputation, feature engineering, and V5 scoring."""
    d = df.copy()
    n = len(d)

    # ── Imputation ─────────────────────────────────────────────────────────
    f11_mean = float(d["f11"].mean())
    f5_median = float(d["f5"].median())

    d["f11"] = d["f11"].fillna(f11_mean)
    d["f5"]  = d["f5"].fillna(f5_median)

    zero_fill = [
        "f4", "f6", "f7", "f8", "f9", "f10",
        "f12", "f13", "f14", "f15", "f16",
        "f17", "f18", "f19", "f20", "f21", "f22", "f23",
    ]
    for col in zero_fill:
        d[col] = d[col].fillna(0.0)

    # ── MNAR missingness flags (captured BEFORE imputation above) ──────────
    # flags use the original df (pre-imputation) to check true missingness
    is_lender          = (df["f17"].notna()).astype(float)
    has_rewards        = (df["f4"].notna()).astype(float)
    has_category_spend = (df["f6"].notna()).astype(float)

    # ── Engineered features ────────────────────────────────────────────────
    f7_pos      = d["f7"].clip(lower=0.0)
    f1_risk_adj = d["f1"] * (1.0 - d["f11"])

    # ── Rank-normalise continuous/monetary features to [0, 1] ─────────────
    def rn(s: pd.Series) -> pd.Series:
        return s.rank(method="average", na_option="keep") / n

    # ── V5_full_flags equation ─────────────────────────────────────────────
    score = (
        # REVENUE BLOCK
        3.0 * rn(d["f5"])
      + 2.0 * rn(f1_risk_adj)
      + 1.5 * rn(f7_pos)
      + 1.5 * rn(d["f6"])
      + 1.0 * rn(d["f10"])
      + 0.8 * rn(d["f9"])

        # RELATIONSHIP DEPTH BLOCK
      + 1.5 * rn(d["f17"])
      + 1.0 * rn(d["f19"])
      + 0.5 * rn(d["f12"])
      + 0.3 * rn(d["f22"])

        # MNAR FLAGS
      + 2.0 * is_lender
      + 0.8 * has_rewards
      + 0.5 * has_category_spend

        # COST BLOCK
      - 2.0 * rn(d["f13"])
      - 1.5 * rn(d["f21"])
      - 1.2 * rn(d["f14"])
      - 0.8 * rn(d["f15"])
      - 0.8 * rn(d["f4"])
      - 0.6 * rn(d["f16"])

        # RISK & CHURN BLOCK
      - 3.0 * d["f3"]
      - 2.5 * rn(d["f11"])
      - 1.5 * d["f2"]
    )

    return score


# ═══════════════════════════════════════════════════════════════════════════
# Profitability Framework responses
# ═══════════════════════════════════════════════════════════════════════════

FRAMEWORK_RESPONSES = {
    "Variables Used": (
        "f1 (Avg Revolve Balance), f2 (Cancellation Calls), f3 (Collection Cancellation Calls), "
        "f4 (Rewards Points Balance), f5 (Total Spend), f6 (Airlines Spend), f7 (Other Spend), "
        "f9 (Lodging Spend), f10 (Dining Spend), f11 (Avg Risk Score), f12 (Login Counts), "
        "f13 (Lounge Access Count), f14 (Airline Credits Used), f15 (Cab Benefits Usage), "
        "f16 (Entertainment Credit Used), f17 (Total Lend Line Amount), f19 (Supplementary Accounts), "
        "f21 (Rewards Points Redeemed), f22 (Emails Opened). "
        "Excluded: f8 (captured via correlated f7/f10), f18 (r=0.93 with f17, redundant), "
        "f20 (weaker than f19), f23 (88% missing, too sparse). "
        "Three engineered binary flags added: is_lender (f17 present), has_rewards (f4 present), "
        "has_category_spend (f6 present)."
    ),

    "Profitability Equation": (
        "score = "
        "3.0*rn(f5) + 2.0*rn(f1*(1-f11)) + 1.5*rn(clip(f7,0)) + 1.5*rn(f6) + 1.0*rn(f10) + 0.8*rn(f9) "
        "[REVENUE] "
        "+ 1.5*rn(f17) + 1.0*rn(f19) + 0.5*rn(f12) + 0.3*rn(f22) "
        "[RELATIONSHIP DEPTH] "
        "+ 2.0*is_lender + 0.8*has_rewards + 0.5*has_category_spend "
        "[MNAR STRUCTURAL FLAGS] "
        "- 2.0*rn(f13) - 1.5*rn(f21) - 1.2*rn(f14) - 0.8*rn(f15) - 0.8*rn(f4) - 0.6*rn(f16) "
        "[BENEFIT & REWARDS COSTS] "
        "- 3.0*f3 - 2.5*rn(f11) - 1.5*f2 "
        "[RISK & CHURN]. "
        "rn(x) = rank(x, method=average) / 500000 maps each feature to [0,1]."
    ),

    "Prediction Logic": (
        "Every customer receives a composite profitability score. The score is a weighted sum of "
        "rank-normalised revenue drivers minus rank-normalised cost and risk drivers, plus binary "
        "structural flags derived from informative missing data patterns. Customers are then ranked "
        "in descending order of score. The top 20% (100,000 customers) constitute the predicted "
        "high-profitability segment. Score range observed: -6.6 to +11.7."
    ),

    "Variable Selection Logic": (
        "Variables were selected through a five-phase data analysis process. "
        "Phase 1 (Data Integrity) identified missingness blocks and winsorization. "
        "Phase 2 (Univariate) profiled distributions, skewness, and zero-inflation. "
        "Phase 3 (Missingness Analysis) classified all major missing blocks as MNAR, confirming "
        "that absence of data carries economic signal. Three high-value flags emerged: is_lender "
        "(correlation with supplementary accounts r=-0.774), has_rewards (missing group shows "
        "-24.9% spend and +60% cancellation rate), has_category_spend (missing group shows "
        "+23,554% increase in collection calls). "
        "Phase 4 (Bivariate) identified f17/f18 near-redundancy (r=0.93) and the f1/f11 "
        "interaction (r=+0.577 confirms revolvers are riskier). f18, f8, f20, f23 were dropped "
        "due to redundancy or sparsity. Phase 5 confirmed all inclusions via sensitivity analysis."
    ),

    "Coefficient/Weight Derivation": (
        "Weights reflect the economic magnitude of each feature's contribution to the Premier "
        "Card P&L, grounded in product knowledge from competition materials. "
        "Highest positive weight: f5 (3.0) — total spend drives interchange revenue and is the "
        "single most reliable revenue signal. "
        "Equal high weight: is_lender (2.0) and f1_risk_adj (2.0) — lending relationship depth "
        "and risk-adjusted revolve income are both strong value drivers. "
        "Highest negative weight: f3 (-3.0) — collection-related cancellation is catastrophic for "
        "profitability. f11 (-2.5) is next as a continuous risk penalty. "
        "Sensitivity analysis (Phase 5) confirmed that is_lender, f5, f11, f1_risk_adj, and f13 "
        "are the most impactful weights (sensitivity > 5%)."
    ),

    "Feature Transformations": (
        "1. Rank normalisation: all continuous monetary features transformed via "
        "rn(x) = rank(x, method=average) / 500000. This handles: (a) winsorization at p99 applied "
        "before data release, (b) heavy right skew across monetary features, (c) incomparable "
        "scales across features. "
        "2. Risk-adjusted revolve: f1_risk_adj = f1 * (1 - f11). Spearman(f1, f11)=+0.577 "
        "confirms revolvers are disproportionately risky; raw f1 overstates interest income. "
        "3. f7 clipped to max(f7, 0): Other Spend can be negative (returns/adjustments); "
        "negative spend is not the same as low spend. "
        "4. Binary MNAR flags: is_lender=1 if f17 originally non-null; has_rewards=1 if f4 "
        "originally non-null; has_category_spend=1 if f6 originally non-null. Flags are computed "
        "before imputation to preserve original missingness signal. "
        "5. Imputation: f11 missing -> population mean (0.034); f5 missing -> median (2166); "
        "all other missing fields -> 0."
    ),

    "Business Logic": (
        "The Premier Rewards Card P&L has four components: "
        "(A) Revenue — interchange income from spend (f5, f6, f7, f9, f10), net interest income "
        "from revolving balances (f1), and fee income from lending relationships (f17). "
        "(B) Relationship depth — customers with more supplementary accounts (f19) generate "
        "household spend; digital engagement (f12, f22) predicts retention. "
        "(C) Costs — rewards program costs scale with redemptions (f21) and outstanding balances "
        "(f4); benefit costs include lounge access (f13, ~$30-50/visit), airline credits (f14, "
        "up to $200/yr), cab benefits (f15), and entertainment credits (f16). "
        "(D) Risk and churn — collection-related cancellations (f3) signal imminent write-off; "
        "the risk score (f11) is a continuous default probability; cancellation calls (f2) signal "
        "churn intent. The MNAR flags capture structural customer type: lenders, rewards members, "
        "and category-tracked customers are systematically more engaged and profitable."
    ),

    "Assumptions": (
        "1. The hidden profitability target is a linear combination of the observable features "
        "and their business-economic roles, consistent with standard card issuer P&L models. "
        "2. Rank normalisation is an appropriate transformation given the competition's ranking "
        "objective (identifying top-20%); absolute score levels are not required to match ground truth. "
        "3. MNAR missingness flags carry independent profitability signal beyond the imputed values. "
        "4. f5 and category spend (f6-f10) are independent spend universes; Spearman(f5, sum(f6-f10))=0.013 "
        "confirms this empirically. "
        "5. f17 and f18 are near-duplicates (r=0.933); including both would double-count the "
        "lending signal, so f18 is excluded. "
        "6. The revolve-risk interaction (f1 * (1-f11)) better represents net interest income than "
        "raw f1, because revolvers are disproportionately risky."
    ),

    "Validation Approach": (
        "Internal validation: Five scoring variants (V1 spend-only through V5 full-flags) were "
        "built and compared on their top-20% predictions. V1 vs V5 overlap is only 47.2%, "
        "confirming that costs, risk, and MNAR flags materially reshape the ranking. "
        "34,853 customers appear in the top-20% of all five variants — these are the robustly "
        "high-profitability individuals that any reasonable equation would agree on. "
        "Sensitivity analysis: each weight in V5 was perturbed ±50%; is_lender (12.7%) and f5 "
        "(9.8%) are the most impactful levers; f3 (0.1%) and has_category_spend (0.3%) are "
        "robust anchors whose weight changes barely affect the top-20% set. "
        "Leaderboard strategy: 10 submissions will be used as controlled experiments starting "
        "with V1 (spend baseline) and V3 (risk-adjusted) before submitting V5, to calibrate "
        "fragile weights against the hidden ground truth."
    ),
}


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def run() -> None:
    print("=" * 60)
    print("PHASE 6 — Building Submission File")
    print("=" * 60)

    # ── 1. Load data ──────────────────────────────────────────────────────
    print("\n[1/5] Loading data …")
    df = load_data(use_cache=True)
    print(f"  Loaded {len(df):,} rows.")

    # ── 2. Compute V5 scores ──────────────────────────────────────────────
    print("\n[2/5] Computing V5_full_flags scores …")
    scores = engineer_and_score(df)
    print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}]")
    top20_cutoff = float(scores.nlargest(100_000).min())
    print(f"  Top-20% cutoff score: {top20_cutoff:.4f}")
    top20_count = int((scores >= top20_cutoff).sum())
    print(f"  Customers at or above cutoff: {top20_count:,}")

    # Build a score series indexed by id
    score_map = pd.Series(scores.values, index=df["id"].values)

    # ── 3. Open the official template ─────────────────────────────────────
    print(f"\n[3/5] Opening template: {TEMPLATE.name} …")
    wb = openpyxl.load_workbook(str(TEMPLATE))

    # ── 4. Fill Predictions sheet ─────────────────────────────────────────
    print("\n[4/5] Writing scores to Predictions sheet …")
    ws_pred = wb["Predictions"]

    # Header check
    assert ws_pred["A1"].value == "ID",         "Expected A1='ID'"
    assert ws_pred["B1"].value == "Prediction", "Expected B1='Prediction'"

    # Write score for each row (row 2 = id 0, row 500001 = id 499999)
    # Template already has IDs in column A.  We write matching score into col B.
    written = 0
    for row_idx in range(2, ws_pred.max_row + 1):
        cid = ws_pred.cell(row=row_idx, column=1).value
        if cid is None:
            continue
        ws_pred.cell(row=row_idx, column=2).value = round(float(score_map[cid]), 6)
        written += 1
        if written % 100_000 == 0:
            print(f"  … wrote {written:,} rows")

    print(f"  Wrote {written:,} prediction scores.")

    # ── 5. Fill Profitability Framework sheet ─────────────────────────────
    print("\n[5/5] Writing Profitability Framework explanations …")
    ws_fw = wb["Profitability Framework"]

    # Column A has Section labels (rows 2–10), column B has Response.
    # Map section label -> response text.
    for row_idx in range(2, ws_fw.max_row + 1):
        section = ws_fw.cell(row=row_idx, column=1).value
        if section and section in FRAMEWORK_RESPONSES:
            cell = ws_fw.cell(row=row_idx, column=2)
            cell.value = FRAMEWORK_RESPONSES[section]
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            print(f"  ✓ {section}")

    # Auto-size column B (approximate)
    ws_fw.column_dimensions["B"].width = 120

    # ── Save ──────────────────────────────────────────────────────────────
    print(f"\n  Saving to: {OUTPUT} …")
    wb.save(str(OUTPUT))
    print(f"  ✓ Saved.")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SUBMISSION READY")
    print("=" * 60)
    print(f"  File:            {OUTPUT}")
    print(f"  Predictions:     500,000 rows scored")
    print(f"  Top-20% cutoff:  {top20_cutoff:.4f}")
    print(f"  Framework:       {len(FRAMEWORK_RESPONSES)} sections filled")
    print("\nNext: upload outputs/submission_v5.xlsx to the competition portal.")


if __name__ == "__main__":
    run()
