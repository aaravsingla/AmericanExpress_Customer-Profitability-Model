"""
Phase K — Fix the missing-category-block scale error (target 0.95)
==================================================================
DISCOVERY (post step-back analysis):
  - 115,698 customers (23.1%) have ALL category spends (f6-f10) missing.
    For them our spend term = f5 only.
  - f5 is on a ~10x smaller scale than category spend: f5 winsor cap $13.6K
    vs f7 cap $146.7K; median catsum/f5 = 8.1 among rows with both.
    (f5 is plausibly a monthly average while categories are 12m totals.)
  - Result: this block is 23.1% of the population but only 1.8% of our
    predicted top-100K. Their revolve balances are actually HIGHER on
    average ($2,835 vs $2,357) than the has-category block.
  - The block is much riskier (46% in collections) — collections-zeroing
    already excludes the bad half — but the clean half with real spend is
    being structurally crushed by the scale mismatch.
  - Simulated: f5 x10 for this block swaps ~5,600 customers into top-100K.

Candidates rescale f5 ONLY for the missing-category block (has-cat rows are
dominated by catsum and were proven insensitive to f5), plus one global
monthly->annual test.

Run:
    source .venv/bin/activate
    python scripts/phase_k_misscat.py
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
OPTIM_DIR = ROOT / "outputs" / "optimized"
OPTIM_DIR.mkdir(parents=True, exist_ok=True)

CATS = ["f6", "f7", "f8", "f9", "f10"]
_IDS = None


def val(df, feat):
    return df[feat].clip(lower=0).fillna(0.0)


def framework(name, eqn):
    return {
        "Variables Used": f"Spend-dollar categories (f6-f10), total spend f5 (scale-corrected for customers without category-level data), risk-discounted net interest on revolving balance (f1, f11, f3). Candidate '{name}'.",
        "Profitability Equation": eqn,
        "Prediction Logic": "Customers ranked by raw-dollar net profitability; top 20% predicted most profitable.",
        "Variable Selection Logic": "23% of customers lack category-level spend data; for them total spend (f5) is the only spend measure, but f5 is reported on a smaller scale (approx monthly vs 12m totals; f5 cap $13.6K vs f7 cap $146.7K). Scale-correcting f5 for this segment restores their true spend magnitude.",
        "Coefficient/Weight Derivation": "Revolve term fixed at its optimum (M=16, k=4, collections-zeroed). The f5 scale factor for the no-category-data segment is calibrated on the public leaderboard around the observed catsum/f5 ratio (~8-12x).",
        "Feature Transformations": "Raw dollars; negatives clipped to 0; missing spend->0; f11 clipped [0,1] mean-imputed; revolve scaled by clip(1-4*f11,0,1)*(1-f3); f5 multiplied by a scale factor only where all category spends are missing.",
        "Business Logic": "Issuer profit = interchange on spend + net interest on revolving balances of active accounts. Customers without category breakdowns still generate interchange proportional to their (scale-corrected) total spend.",
        "Assumptions": "1. f5 is measured on a smaller scale than 12m category totals. 2. Collections accounts yield no net interest. 3. Public LB generalises to private split.",
        "Validation Approach": "Bracketed scale-factor search for the no-category segment with all other terms frozen at their previously validated optima.",
    }


def write_submission(score, path, fw):
    score_map = pd.Series(score.values, index=_IDS)
    wb = openpyxl.load_workbook(str(TEMPLATE))
    ws = wb["Predictions"]
    for r in range(2, ws.max_row + 1):
        cid = ws.cell(row=r, column=1).value
        if cid is not None:
            ws.cell(row=r, column=2).value = round(float(score_map[cid]), 6)
    wsf = wb["Profitability Framework"]
    for r in range(2, wsf.max_row + 1):
        sec = wsf.cell(row=r, column=1).value
        if sec and sec in fw:
            c = wsf.cell(row=r, column=2)
            c.value = fw[sec]
            c.alignment = Alignment(wrap_text=True, vertical="top")
    wsf.column_dimensions["B"].width = 120
    wb.save(str(path))


def run():
    global _IDS
    print("=" * 60)
    print("PHASE K — Missing-category f5 scale fix (target 0.95)")
    print("=" * 60)
    df = load_data(use_cache=True)
    _IDS = df["id"].values

    catsum = sum(val(df, c) for c in CATS)
    f5 = val(df, "f5")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    rev = 16.0 * val(df, "f1") * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * (1 - df["f3"].fillna(0))
    miss_cat = df[CATS].isna().all(axis=1).astype(float)

    def score_with_boost(mult):
        # f5 weight = 1 for has-cat rows, `mult` for missing-cat rows
        return catsum + f5 * (1 + (mult - 1) * miss_cat) + rev

    candidates = [
        ("K1_misscat_f5x8",  score_with_boost(8.0),
         "catsum + f5*(x8 if no-cat-data else x1) + 16*f1*clip(1-4*f11)*(1-f3)"),
        ("K2_misscat_f5x4",  score_with_boost(4.0),
         "catsum + f5*(x4 if no-cat-data else x1) + 16*f1*clip(1-4*f11)*(1-f3)"),
        ("K3_misscat_f5x12", score_with_boost(12.0),
         "catsum + f5*(x12 if no-cat-data else x1) + 16*f1*clip(1-4*f11)*(1-f3)"),
        # Global monthly->annual hypothesis: f5*12 for EVERYONE
        ("K4_global_f5x12",  catsum + 12.0 * f5 + rev,
         "catsum + 12*f5 (all customers) + 16*f1*clip(1-4*f11)*(1-f3)"),
    ]

    print(f"\nGenerating {len(candidates)} candidates …\n")
    manifest = []
    for name, score, eqn in candidates:
        path = OPTIM_DIR / f"{name}.xlsx"
        write_submission(score, path, framework(name, eqn))
        manifest.append({"file": path.name, "equation": eqn, "leaderboard_score": ""})
        print(f"  ✓ {path.name:<24s} — {eqn}")

    pd.DataFrame(manifest).to_csv(OPTIM_DIR / "phaseK_manifest.csv", index=False)
    print(f"\n✓ Manifest: {OPTIM_DIR / 'phaseK_manifest.csv'}")

    print("""
============================================================
UPLOAD PROTOCOL (sequential — baseline to beat = 0.919)
============================================================
  Step 1: K1 (x8 — the measured catsum/f5 median ratio).
            K1 > 0.919  -> upload K3 (x12) to test higher.
            K1 <= 0.919 -> upload K2 (x4) to test gentler.
  Step 2: whichever direction improved, optionally bracket once more.
  Step 3: K4 (global f5 x12) — independent 1-shot test of the
          monthly-vs-annual units hypothesis for ALL customers.

  Fallback stays G_k4_m16_noColl (0.919).
""")


if __name__ == "__main__":
    run()
