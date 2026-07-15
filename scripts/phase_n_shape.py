"""
Phase N — Discount-shape test (exponential vs linear clip)
==========================================================
Boundary diagnostics (rank 90K-110K band): revolve term ~50% of score, only
2.8% have f11>0.1. The linear clip(1-4*f11) zeroes revolve at f11>=0.25 but is
LINEAR below it. An exponential discount exp(-c*f11) is convex — it discounts
mid-risk revolvers harder while never fully zeroing — a different shape with
the same parameter count. If the true formula uses expected-loss compounding,
exp shape should win.

Baseline to beat: 0.919 (spendsum + 16*f1*clip(1-4*f11)*(1-f3)).

Run:
    source .venv/bin/activate
    python scripts/phase_n_shape.py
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
        "Variables Used": f"Spend-dollar categories (f5-f10); net interest on revolving balance (f1) with exponential default-risk discount (f11), zeroed for collections (f3). Candidate '{name}'.",
        "Profitability Equation": eqn,
        "Prediction Logic": "Customers ranked by raw-dollar net profitability; top 20% predicted most profitable.",
        "Variable Selection Logic": "Profit = interchange on spend + net interest on revolving balances. The exponential discount exp(-c*f11) models compounding expected credit loss, discounting mid-risk revolvers more sharply than a linear discount.",
        "Coefficient/Weight Derivation": "Revolve multiplier fixed near its validated optimum; exponential decay rate c calibrated on the public leaderboard against the linear-clip baseline.",
        "Feature Transformations": "Raw dollars; negatives clipped to 0; missing spend->0; f11 clipped [0,1] mean-imputed; revolve scaled by exp(-c*f11)*(1-f3).",
        "Business Logic": "Net interest income falls off multiplicatively with default probability (survival-style discounting), and is eliminated for accounts already in collections.",
        "Assumptions": "1. Raw-dollar profit target. 2. Expected-loss discounting is multiplicative/convex rather than linear. 3. Public LB generalises to private split.",
        "Validation Approach": "Single shape change vs the frozen linear-clip baseline (0.919); adopted only if clearly better (>+0.005) to avoid fitting public-split noise.",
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
    print("PHASE N — Exponential discount shape (baseline 0.919)")
    print("=" * 60)
    df = load_data(use_cache=True)
    _IDS = df["id"].values

    spend = val(df, "f5") + sum(val(df, c) for c in CATS)
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    nocoll = 1 - df["f3"].fillna(0)

    # exp(-c*f11): at c=10, f11=0.326 -> 0.038 (near-zero like the clip);
    # at c=6, f11=0.326 -> 0.14 (gentler tail).
    candidates = [
        ("N1_exp10_m16", spend + 16.0 * f1 * np.exp(-10.0 * f11) * nocoll,
         "spendsum + 16*f1*exp(-10*f11)*(1-f3)"),
        ("N2_exp6_m16", spend + 16.0 * f1 * np.exp(-6.0 * f11) * nocoll,
         "spendsum + 16*f1*exp(-6*f11)*(1-f3)"),
    ]

    manifest = []
    for name, score, eqn in candidates:
        path = OPTIM_DIR / f"{name}.xlsx"
        write_submission(score, path, framework(name, eqn))
        manifest.append({"file": path.name, "equation": eqn, "leaderboard_score": ""})
        print(f"  ✓ {path.name:<18s} — {eqn}")

    pd.DataFrame(manifest).to_csv(OPTIM_DIR / "phaseN_manifest.csv", index=False)
    print(f"\n✓ Manifest: {OPTIM_DIR / 'phaseN_manifest.csv'}")
    print("\nUpload N1 in Batch 1. N2 only if N1 > 0.919.")


if __name__ == "__main__":
    run()
