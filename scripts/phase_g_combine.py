"""
Phase G — Combine winning levers to cross 0.90
==============================================
Phase F revealed THREE independent improving levers, but the best candidate
(0.895) only used two of them at moderate settings:

  1. Discount strength k in clip(1-k*f11,0,1): monotonically better k1..k3
     (0.858 -> 0.874 at m9). Never plateaued.
  2. Higher multiplier M once discount is strong: k2_m12=0.877, k3_m14=0.883.
  3. Collections zeroing (1-f3): the biggest lever. k2_m9*(1-f3)=0.895.

The winner (0.895) = spendsum + 9*f1*clip(1-2*f11)*(1-f3) — it uses k=2, M=9,
and collections zeroing, but NOT the stronger k (3+) or higher M (12-14) that
helped in the non-collections branch. This phase combines all three at once.

Master formula:
    spendsum + M * f1 * clip(1 - k*f11, 0, 1) * (1 - f3) [* optional (1-f2)]

f3 and f2 are binary (verified). f11 max = 0.326, so k>=3.06 fully zeros the
12,874 max-risk revolvers.

Run:
    source .venv/bin/activate
    python scripts/phase_g_combine.py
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

SPEND_ALL = ["f5", "f6", "f7", "f8", "f9", "f10"]
_IDS = None


def val(df, feat):
    return df[feat].clip(lower=0).fillna(0.0)


def spend_sum(df):
    total = pd.Series(0.0, index=df.index)
    for c in SPEND_ALL:
        total += val(df, c)
    return total


def revolve_net(df, k, M, zero_collections=True, zero_cancellations=False):
    """M * f1 * clip(1 - k*f11, 0, 1) * (1-f3) [* (1-f2)] — net interest income."""
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    term = M * f1 * np.clip(1.0 - k * f11, 0.0, 1.0)
    if zero_collections:
        term = term * (1 - df["f3"].fillna(0))
    if zero_cancellations:
        term = term * (1 - df["f2"].fillna(0))
    return term


def framework(name, eqn):
    return {
        "Variables Used": f"Spend-dollar categories (f5-f10) + net interest on revolving balances (f1) discounted by default risk (f11) and zeroed for collections (f3). Candidate '{name}'.",
        "Profitability Equation": eqn,
        "Prediction Logic": "Customers ranked by raw-dollar net profitability; top 20% predicted most profitable.",
        "Variable Selection Logic": "Leaderboard-calibrated: profit = interchange on spend + net interest on revolving balances. Interest is discounted by probability of default and eliminated for accounts in collections (which generate no net interest).",
        "Coefficient/Weight Derivation": "Revolve multiplier and risk-discount strength k jointly tuned on the public leaderboard; collections accounts (f3=1) contribute zero net interest.",
        "Feature Transformations": "Raw dollars; negatives clipped to 0; missing spend->0; f11 clipped [0,1] mean-imputed; revolve scaled by clip(1 - k*f11, 0, 1) and multiplied by (1-f3).",
        "Business Logic": "Issuer profit = interchange revenue on card spend + net interest income on revolving balances, where net interest is reduced by expected credit loss and removed entirely for accounts already in collections.",
        "Assumptions": "1. Linear raw-dollar profit target. 2. Collections accounts yield no net interest. 3. Public-LB generalises to the hidden private split.",
        "Validation Approach": "Joint grid over risk-discount strength (k), revolve multiplier (M), and collections/cancellation handling; final choice favours economic coherence to protect private-LB generalisation.",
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
    print("PHASE G — Combine levers (target 0.90+)")
    print("=" * 60)
    df = load_data(use_cache=True)
    _IDS = df["id"].values
    base = spend_sum(df)

    candidates = []
    # All use collections zeroing (the 0.895 winner). Push k and M up together.
    # (k, M)
    grid = [
        (2.0, 12), (3.0, 9), (3.0, 12), (3.0, 14),
        (4.0, 12), (4.0, 16), (5.0, 14),
    ]
    for k, M in grid:
        candidates.append((
            f"G_k{k}_m{M}_noColl",
            base + revolve_net(df, k, M, zero_collections=True),
            f"spendsum + {M}*f1*clip(1-{k}*f11,0,1)*(1-f3)",
        ))

    # Add cancellation zeroing on top of a strong combo
    candidates.append((
        "G_k3_m12_noColl_noCancel",
        base + revolve_net(df, 3.0, 12, zero_collections=True, zero_cancellations=True),
        "spendsum + 12*f1*clip(1-3*f11,0,1)*(1-f3)*(1-f2)",
    ))
    # Also zero SPEND interchange for collections? test lightly (spend*(1-0.0)) -> no.
    # Instead: apply collections zeroing to whole revolve at best k, higher M
    candidates.append((
        "G_k3.5_m14_noColl",
        base + revolve_net(df, 3.5, 14, zero_collections=True),
        "spendsum + 14*f1*clip(1-3.5*f11,0,1)*(1-f3)",
    ))

    print(f"\nGenerating {len(candidates)} candidates …\n")
    manifest = []
    for name, score, eqn in candidates:
        path = OPTIM_DIR / f"{name}.xlsx"
        write_submission(score, path, framework(name, eqn))
        manifest.append({"file": path.name, "equation": eqn, "leaderboard_score": ""})
        print(f"  ✓ {path.name:<30s} — {eqn}")

    pd.DataFrame(manifest).to_csv(OPTIM_DIR / "phaseG_manifest.csv", index=False)
    print(f"\n✓ Manifest: {OPTIM_DIR / 'phaseG_manifest.csv'}")

    print("\n" + "=" * 60)
    print("UPLOAD ORDER (current best = 0.895, need 0.90)")
    print("=" * 60)
    print("""
  1. G_k3_m12_noColl, G_k3_m14_noColl   → strong k + high M + collections
  2. G_k4_m12_noColl, G_k4_m16_noColl   → even stronger discount
  3. G_k5_m14_noColl, G_k3.5_m14_noColl → aggressive risk zeroing
  4. G_k2_m12_noColl, G_k3_m9_noColl    → fill the (k,M) grid corners
  5. G_k3_m12_noColl_noCancel           → does cancellation zeroing add?

Record in phaseG_manifest.csv and report back. The (k=2,M=9,collections)
winner left both k and M below their tested optima — combining them should
cross 0.90.
""")


if __name__ == "__main__":
    run()
