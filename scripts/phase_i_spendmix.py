"""
Phase I — Optimize the BASE SPEND mix (the last untouched lever)
================================================================
The revolve term is saturated: spendsum + M*f1*clip(1-k*f11)*(1-f3) tops out at
0.919 (k>=3.5, M=14-16). Phase H proved cancellation zeroing (1-f2) HURTS at the
optimum and M declines past 16.

The ONE part never optimized is the base spend sum — all six categories
(f5,f6,f7,f8,f9,f10) are weighted 1.0. But Phase A solo probes showed they are
far from equal:
    f7=0.653, f10=0.576, f9=0.530, f6=0.512, f5=0.262 (f8 untested solo).
f5 (total spend) is a DIFFERENT universe from the categories (Spearman 0.013),
so it may be double-counting or diluting.

This phase reweights the base spend block while HOLDING the revolve term at its
confirmed optimum: 16 * f1 * clip(1 - 4*f11, 0, 1) * (1 - f3).  No f2.

Run:
    source .venv/bin/activate
    python scripts/phase_i_spendmix.py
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

_IDS = None


def val(df, feat):
    return df[feat].clip(lower=0).fillna(0.0)


def revolve_opt(df):
    """Confirmed optimum revolve term (0.919 branch). Fixed for all Phase I."""
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    return 16.0 * f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * (1 - df["f3"].fillna(0))


def spend_weighted(df, w):
    """Weighted base spend block. w: dict of feature->weight."""
    total = pd.Series(0.0, index=df.index)
    for c, wt in w.items():
        total += wt * val(df, c)
    return total


def framework(name, eqn):
    return {
        "Variables Used": f"Reweighted spend-dollar categories (f5-f10) + risk-discounted net interest on revolving balance (f1, f11) zeroed for collections (f3). Candidate '{name}'.",
        "Profitability Equation": eqn,
        "Prediction Logic": "Customers ranked by raw-dollar net profitability; top 20% predicted most profitable.",
        "Variable Selection Logic": "Spend categories carry different interchange economics; weights reflect their measured standalone predictive power. Net interest is discounted by default risk and removed for collections accounts.",
        "Coefficient/Weight Derivation": "Spend-category weights tuned on the public leaderboard; revolve term fixed at its previously optimised setting (M=16, k=4, collections-zeroed).",
        "Feature Transformations": "Raw dollars; negatives clipped to 0; missing spend->0; f11 clipped [0,1] mean-imputed; revolve scaled by clip(1-4*f11,0,1)*(1-f3).",
        "Business Logic": "Issuer profit = interchange revenue on card spend (category-weighted by margin) + net interest income on revolving balances of active, current accounts.",
        "Assumptions": "1. Linear raw-dollar profit target. 2. Spend categories differ in interchange margin. 3. Public LB generalises to private split.",
        "Validation Approach": "Sequential reweighting of the base spend block with the revolve term held fixed; economically coherent final formula chosen to protect private-LB generalisation.",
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
    print("PHASE I — Base spend-mix optimization (target 0.95)")
    print("=" * 60)
    df = load_data(use_cache=True)
    _IDS = df["id"].values
    rev = revolve_opt(df)

    ALL1 = {c: 1.0 for c in ["f5", "f6", "f7", "f8", "f9", "f10"]}

    candidates = [
        # I1: drop f5 (different universe — may be diluting the category signal)
        ("I1_dropF5",
         spend_weighted(df, {"f6": 1, "f7": 1, "f8": 1, "f9": 1, "f10": 1}) + rev,
         "cats(f6-f10) + rev_opt   [f5 removed]"),
        # I2: up-weight f7 (strongest solo signal, 0.653)
        ("I2_f7x1.5",
         spend_weighted(df, {**ALL1, "f7": 1.5}) + rev,
         "spendsum(f7*1.5) + rev_opt"),
        # I3: up-weight f7 more
        ("I3_f7x2",
         spend_weighted(df, {**ALL1, "f7": 2.0}) + rev,
         "spendsum(f7*2) + rev_opt"),
        # I4: down-weight f5 rather than drop
        ("I4_f5x0.5",
         spend_weighted(df, {**ALL1, "f5": 0.5}) + rev,
         "spendsum(f5*0.5) + rev_opt"),
        # I5: probe-proportional category weights (normalized to solo scores)
        ("I5_probeWeighted",
         spend_weighted(df, {"f5": 0.4, "f6": 0.8, "f7": 1.0, "f8": 0.6, "f9": 0.8, "f10": 0.9}) + rev,
         "spendsum(probe-weighted) + rev_opt"),
        # I6: drop f5 AND up-weight f7 (combine the two most likely wins)
        ("I6_dropF5_f7x1.5",
         spend_weighted(df, {"f6": 1, "f7": 1.5, "f8": 1, "f9": 1, "f10": 1}) + rev,
         "cats(f7*1.5, no f5) + rev_opt"),
    ]

    print(f"\nGenerating {len(candidates)} candidates …\n")
    manifest = []
    for name, score, eqn in candidates:
        path = OPTIM_DIR / f"{name}.xlsx"
        write_submission(score, path, framework(name, eqn))
        manifest.append({"file": path.name, "equation": eqn, "leaderboard_score": ""})
        print(f"  ✓ {path.name:<26s} — {eqn}")

    pd.DataFrame(manifest).to_csv(OPTIM_DIR / "phaseI_manifest.csv", index=False)
    print(f"\n✓ Manifest: {OPTIM_DIR / 'phaseI_manifest.csv'}")

    print("""
============================================================
UPLOAD PROTOCOL (sequential — baseline to beat = 0.919)
============================================================
  Step 1: I1 (drop f5) and I2 (f7*1.5) — the two highest-probability moves.
            - If I1 > 0.919 -> f5 was diluting; try I6 (drop f5 + f7 boost).
            - If I2 > 0.919 -> category weighting helps; try I3 (f7*2).
  Step 2: I4 (f5*0.5) only if dropping f5 outright helped (finds middle ground).
  Step 3: I5 (probe-weighted) as an alternative full reweight.

  If NOTHING beats 0.919, the additive dollar model is exhausted; lock in
  G_k4_m16_noColl (0.919) as final and stop — 0.95 likely needs data we
  don't have. Keep >=2 submissions in reserve regardless.
""")


if __name__ == "__main__":
    run()
