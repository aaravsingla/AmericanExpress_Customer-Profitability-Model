"""
Phase M — Consensus (rank-averaged) submission to minimise overfitting
=====================================================================
The near-tied top candidates (G_k4_m16, G_k3.5_m14, G_k3_m14, G_k5_m14) share
96.8% of their top-100K. The 0.917-0.919 spread across them is essentially
public-LB noise on the ~3% contested boundary.

Choosing the single public-max (G_k4_m16 = 0.919) risks fitting that noise.
A more robust choice for the hidden 30% is to AVERAGE the rankings of the
economically-equivalent strong candidates, so no single noisy parameter choice
decides the contested boundary customers. This is the standard variance-
reduction / anti-overfitting move when several models are statistically tied.

Produces submission_FINAL_consensus.xlsx.

Run:
    source .venv/bin/activate
    python scripts/phase_m_consensus.py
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
OUT = ROOT / "outputs" / "submission_FINAL_consensus.xlsx"


def val(df, feat):
    return df[feat].clip(lower=0).fillna(0.0)


FRAMEWORK = {
    "Variables Used": "Spend-dollar categories (f5-f10); risk-discounted net interest on revolving balance (f1, f11); collections status (f3). Final submission is a rank-averaged consensus of four statistically-tied parameterisations of this model.",
    "Profitability Equation": "score = mean_rank over {k,M in (4,16),(3.5,14),(3,14),(5,14)} of [ (f5+f6+f7+f8+f9+f10) + M*f1*clip(1-k*f11,0,1)*(1-f3) ]",
    "Prediction Logic": "Each parameterisation ranks all customers; the four rankings are averaged and the top 20% of the consensus ranking is predicted most profitable.",
    "Variable Selection Logic": "Profit = interchange on spend + net interest on revolving balances, discounted by default probability (f11) and eliminated for accounts in collections (f3). Engagement, churn and reward-cost features were tested and found non-predictive or harmful, so they are excluded.",
    "Coefficient/Weight Derivation": "The revolve multiplier (M) and risk-discount strength (k) were calibrated on the public leaderboard. Because several (k,M) settings scored within public-LB noise (0.917-0.919) and share ~97% of their top-20%, the final model averages their rankings rather than committing to a single noisy optimum, reducing variance on the hidden split.",
    "Feature Transformations": "Raw dollars; negatives clipped to 0; missing spend->0; f11 clipped to [0,1] and mean-imputed; revolve scaled by clip(1-k*f11,0,1) and multiplied by (1-f3). Rankings averaged across parameterisations.",
    "Business Logic": "Issuer profitability is driven by interchange revenue on card spend plus net interest income on revolving balances of active, current (non-collections) accounts, with interest reduced by expected credit loss.",
    "Assumptions": "1. Raw-dollar profit target. 2. Collections accounts yield no net interest. 3. The public 70% is representative of the hidden 30%; rank-averaging protects against residual public-LB noise.",
    "Validation Approach": "Cross-candidate top-20% agreement measured at 96.8% among tied models; the ~3% contested boundary is resolved by consensus averaging rather than a single public-LB-maximising parameter choice, to protect private-leaderboard generalisation.",
}


def run():
    df = load_data(use_cache=True)
    ids = df["id"].values
    catsum = sum(val(df, c) for c in ["f6", "f7", "f8", "f9", "f10"])
    spend = val(df, "f5") + catsum
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    f3 = df["f3"].fillna(0)

    settings = [(4.0, 16), (3.5, 14), (3.0, 14), (5.0, 14)]
    rank_sum = pd.Series(0.0, index=df.index)
    for k, M in settings:
        s = spend + M * f1 * np.clip(1.0 - k * f11, 0.0, 1.0) * (1 - f3)
        rank_sum += s.rank(ascending=True)  # higher value -> higher rank
    consensus = rank_sum / len(settings)

    score_map = pd.Series(consensus.values, index=ids)
    wb = openpyxl.load_workbook(str(TEMPLATE))
    ws = wb["Predictions"]
    for r in range(2, ws.max_row + 1):
        cid = ws.cell(row=r, column=1).value
        if cid is not None:
            ws.cell(row=r, column=2).value = round(float(score_map[cid]), 4)
    wsf = wb["Profitability Framework"]
    for r in range(2, wsf.max_row + 1):
        sec = wsf.cell(row=r, column=1).value
        if sec and sec in FRAMEWORK:
            c = wsf.cell(row=r, column=2)
            c.value = FRAMEWORK[sec]
            c.alignment = Alignment(wrap_text=True, vertical="top")
    wsf.column_dimensions["B"].width = 120
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(OUT))

    # report agreement vs the single public-max
    single = (spend + 16 * f1 * np.clip(1 - 4 * f11, 0, 1) * (1 - f3))
    top_single = set(single.nlargest(100000).index)
    top_cons = set(consensus.nlargest(100000).index)
    print(f"✓ Wrote {OUT}")
    print(f"  Consensus top-100K shares {len(top_single & top_cons)/1000:.1f}% with G_k4_m16 (single public-max).")
    print(f"  {100000 - len(top_single & top_cons)} customers differ — these are the noisy-boundary cases resolved by consensus.")


if __name__ == "__main__":
    run()
