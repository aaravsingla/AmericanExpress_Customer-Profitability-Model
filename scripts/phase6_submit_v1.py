"""
Phase 6 (V1): Build submission_v1.xlsx — spend-only baseline
============================================================
Produces outputs/submission_v1.xlsx using the V1_spend_only scoring variant.

Run:
    source .venv/bin/activate
    python scripts/phase6_submit_v1.py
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
from scripts.phase5_scoring import engineer_features, score_v1_spend_only

TEMPLATE = ROOT / "data" / "campus_challenge_r1_submission_template.xlsx"
OUTPUT = ROOT / "outputs" / "submission_v1.xlsx"
(ROOT / "outputs").mkdir(exist_ok=True)

FRAMEWORK_RESPONSES = {
    "Variables Used": (
        "f5 (Total Spend), f6 (Airlines Spend), f7 (Other Spend), f9 (Lodging Spend), "
        "f10 (Dining Spend). "
        "This is the V1 spend-only baseline: no cost, risk, relationship, or missingness-flag "
        "features are included. Purpose is leaderboard calibration against more complete models."
    ),
    "Profitability Equation": (
        "score = 3.0*rn(f5) + 1.5*rn(clip(f7,0)) + 1.5*rn(f6) + 1.0*rn(f10) + 0.8*rn(f9). "
        "rn(x) = rank(x, method=average) / 500000."
    ),
    "Prediction Logic": (
        "Each customer receives a spend-based profitability proxy. Customers are ranked by score "
        "in descending order. The top 20% (100,000 customers) are predicted as most profitable. "
        "This variant tests whether spend volume alone aligns with the hidden target."
    ),
    "Variable Selection Logic": (
        "V1 intentionally uses only spend signals identified in Phases 2 and 4 as primary revenue "
        "drivers. f5 is the main anchor; f6/f9/f10 add category-level spend; f7 adds the independent "
        "other-spend universe (Spearman(f5, f7)=0.013). No risk or cost terms are included so "
        "leaderboard feedback can quantify how much V3/V5 improvements help."
    ),
    "Coefficient/Weight Derivation": (
        "Weights prioritize total spend (3.0), then other spend and airlines (1.5 each), then "
        "dining (1.0) and lodging (0.8). These are business-prioritized spend weights, not tuned "
        "to leaderboard labels."
    ),
    "Feature Transformations": (
        "1. Rank normalisation on all spend features. "
        "2. f7 clipped to max(f7, 0) before ranking. "
        "3. Missing f5 imputed with median; other spend fields zero-filled for rank computation."
    ),
    "Business Logic": (
        "Hypothesis: higher card spend generally implies higher interchange revenue and therefore "
        "higher profitability, even before subtracting rewards/benefit costs or risk penalties."
    ),
    "Assumptions": (
        "1. Spend is the dominant hidden signal. "
        "2. Ranking objective makes rank-normalised spend features appropriate. "
        "3. This model is a calibration baseline, not the final production equation."
    ),
    "Validation Approach": (
        "Submit V1 first and compare leaderboard score against V3 and V5. "
        "If V1 is close to V5, spend-only logic may be sufficient; if V5 is much higher, "
        "cost/risk/flag components are important."
    ),
}


def build_submission() -> None:
    print("=" * 60)
    print("PHASE 6 (V1) — Building submission_v1.xlsx")
    print("=" * 60)

    df = load_data(use_cache=True)
    d = engineer_features(df)
    scores = score_v1_spend_only(d)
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
