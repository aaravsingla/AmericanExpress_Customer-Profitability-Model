"""
Phase 6 (V3): Build submission_v3.xlsx — risk-adjusted net spend
================================================================
Produces outputs/submission_v3.xlsx using the V3_risk_adjusted scoring variant.

Run:
    source .venv/bin/activate
    python scripts/phase6_submit_v3.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import warnings
import pandas as pd
import openpyxl
from openpyxl.styles import Alignment

warnings.filterwarnings("ignore")

from src.load import load_data
from scripts.phase5_scoring import engineer_features, score_v3_risk_adjusted

TEMPLATE = ROOT / "data" / "campus_challenge_r1_submission_template.xlsx"
OUTPUT = ROOT / "outputs" / "submission_v3.xlsx"
(ROOT / "outputs").mkdir(exist_ok=True)

FRAMEWORK_RESPONSES = {
    "Variables Used": (
        "Revenue/spend: f5, f6, f7, f9, f10, f1 (risk-adjusted revolve), f17 (lend line). "
        "Costs: f4, f13, f14, f15, f16, f21. "
        "Risk/churn: f2, f3, f11. "
        "Excluded from V3: MNAR flags (is_lender, has_rewards, has_category_spend), f19, f12, f22."
    ),
    "Profitability Equation": (
        "score = [3.0*rn(f5) + 1.5*rn(clip(f7,0)) + 1.5*rn(f6) + 1.0*rn(f10) + 0.8*rn(f9) "
        "+ 2.0*rn(f1*(1-f11)) + 1.0*rn(f17)] "
        "- [1.5*rn(f13) + 1.2*rn(f14) + 0.8*rn(f15) + 0.6*rn(f16) + 1.0*rn(f21) + 0.5*rn(f4)] "
        "- [3.0*f3 + 1.5*f2 + 2.5*rn(f11)]. "
        "rn(x) = rank(x, method=average) / 500000."
    ),
    "Prediction Logic": (
        "Each customer receives a net profitability score: spend and revolve revenue plus lend-line "
        "depth, minus benefit/rewards costs and risk/churn penalties. Customers are ranked descending; "
        "top 20% are predicted most profitable."
    ),
    "Variable Selection Logic": (
        "V3 adds the key economic layers missing in V1: revolve income (risk-adjusted), lending "
        "relationship depth, benefit/rewards costs, and explicit risk/churn penalties. "
        "Phase 4 showed f1 and f11 are positively correlated (r=+0.577), so revolve is modeled as "
        "f1*(1-f11). MNAR flags are intentionally excluded here to isolate value of risk/cost logic."
    ),
    "Coefficient/Weight Derivation": (
        "Spend weights match V1. Added positive weights: f1_risk_adj (2.0), f17 (1.0). "
        "Cost weights reflect benefit/rewards leakage. Risk penalties prioritize f3 (-3.0), "
        "then f11 (-2.5), then f2 (-1.5), based on business severity observed in Phases 2-4."
    ),
    "Feature Transformations": (
        "1. Rank normalisation for continuous monetary features. "
        "2. f1_risk_adj = f1 * (1 - f11). "
        "3. f7 clipped to max(f7, 0). "
        "4. f11 missing -> population mean; f5 missing -> median; other missing -> 0."
    ),
    "Business Logic": (
        "V3 represents a partial P&L: revenue from spend/revolve/lending minus direct program costs "
        "and risk losses. It tests whether Amex's hidden target rewards risk-adjusted net economics "
        "before adding structural missingness flags used in V5."
    ),
    "Assumptions": (
        "1. Risk and cost terms materially improve ranking over spend-only V1. "
        "2. Missingness flags add incremental value beyond V3 (tested in V5). "
        "3. Rank-based scoring remains appropriate for top-20% identification."
    ),
    "Validation Approach": (
        "Submit V3 after V1 and before V5. Compare all three leaderboard scores. "
        "Expected pattern if model direction is correct: V1 < V3 <= V5."
    ),
}


def build_submission() -> None:
    print("=" * 60)
    print("PHASE 6 (V3) — Building submission_v3.xlsx")
    print("=" * 60)

    df = load_data(use_cache=True)
    d = engineer_features(df)
    scores = score_v3_risk_adjusted(d)
    score_map = pd.Series(scores.values, index=df["id"].values)

    print(f"Score range: [{scores.min():.4f}, {scores.max():.4f}]")
    top20_cutoff = float(scores.nlargest(100_000).min())
    print(f"Top-20% cutoff: {top20_cutoff:.4f}")

    wb = openpyxl.load_workbook(str(TEMPLATE))
    ws_pred = wb["Predictions"]

    written = 0
    for row_idx in range(2, ws_pred.max_row + 1):
        cid = ws_pred.cell(row=row_idx, column=1).value
        if cid is None:
            continue
        ws_pred.cell(row=row_idx, column=2).value = round(float(score_map[cid]), 6)
        written += 1

    ws_fw = wb["Profitability Framework"]
    for row_idx in range(2, ws_fw.max_row + 1):
        section = ws_fw.cell(row=row_idx, column=1).value
        if section and section in FRAMEWORK_RESPONSES:
            cell = ws_fw.cell(row=row_idx, column=2)
            cell.value = FRAMEWORK_RESPONSES[section]
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    ws_fw.column_dimensions["B"].width = 120
    wb.save(str(OUTPUT))

    print(f"Wrote {written:,} predictions -> {OUTPUT}")


if __name__ == "__main__":
    build_submission()
