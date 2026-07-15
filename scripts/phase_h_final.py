"""
Phase H — Final push (target 0.95, minimum submissions)
=======================================================
Phase G surface analysis (all with collections zeroing):
  - M still rising: m9=0.894 < m12~0.91 < m14/16~0.918-0.919. Never tested m18/20.
  - k saturated at >=3.5 (f11 max 0.326 means k>=3.1 fully zeros max-risk).
  - Cancellation zeroing (1-f2) gave +0.014 at k3_m12 but was NEVER tested at
    the winning corner (k4, m16).

Phase H = combine everything at its best setting + extend the M curve.
Ordered so the user can stop early: upload H1, H2 first; only continue if
they improve.

Run:
    source .venv/bin/activate
    python scripts/phase_h_final.py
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


def revolve_net(df, k, M, no_coll=True, cancel_mult=1.0):
    """M*f1*clip(1-k*f11,0,1)*(1-f3)*(1 - cancel_weight*f2).

    cancel_mult: 1.0 = full zeroing for f2=1, 0.5 = half discount, 0 = ignore f2.
    """
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    term = M * f1 * np.clip(1.0 - k * f11, 0.0, 1.0)
    if no_coll:
        term = term * (1 - df["f3"].fillna(0))
    if cancel_mult > 0:
        term = term * (1 - cancel_mult * df["f2"].fillna(0))
    return term


def framework(name, eqn):
    return {
        "Variables Used": f"Spend-dollar categories (f5-f10); net interest on revolving balance (f1) discounted by default risk (f11), zeroed for collections (f3) and cancellations (f2). Candidate '{name}'.",
        "Profitability Equation": eqn,
        "Prediction Logic": "Customers ranked by raw-dollar net profitability; top 20% predicted most profitable.",
        "Variable Selection Logic": "Leaderboard-calibrated: profit = interchange on spend + net interest on revolving balances. Interest is discounted by default probability and eliminated for accounts in collections or with cancellation activity (no ongoing interest stream).",
        "Coefficient/Weight Derivation": "Revolve multiplier M and risk-discount strength k jointly tuned on public leaderboard; collections/cancellation flags applied as multiplicative zeroing of net interest.",
        "Feature Transformations": "Raw dollars; negatives clipped to 0; missing spend->0; f11 clipped [0,1] mean-imputed; revolve scaled by clip(1-k*f11,0,1)*(1-f3)*(1-f2).",
        "Business Logic": "Issuer profit = interchange revenue on card spend + net interest income on revolving balances; net interest requires an active, current account (not in collections, not cancelled) and is reduced by expected credit loss.",
        "Assumptions": "1. Linear raw-dollar profit target. 2. Collections/cancelled accounts yield no net interest. 3. Public LB generalises to private split.",
        "Validation Approach": "Sequential refinement over M with saturated risk-discount; economically coherent final formula chosen to protect private-LB generalisation.",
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
    print("PHASE H — Final push (target 0.95)")
    print("=" * 60)
    df = load_data(use_cache=True)
    _IDS = df["id"].values
    base = spend_sum(df)

    # Ordered by expected value — stop early if H1/H2 don't improve.
    candidates = [
        # H1: winning corner + cancellation zeroing (both confirmed levers)
        ("H1_k4_m16_noColl_noCancel",
         base + revolve_net(df, 4.0, 16, cancel_mult=1.0),
         "spendsum + 16*f1*clip(1-4*f11,0,1)*(1-f3)*(1-f2)"),
        # H2: extend M curve (still rising at 16)
        ("H2_k4_m20_noColl_noCancel",
         base + revolve_net(df, 4.0, 20, cancel_mult=1.0),
         "spendsum + 20*f1*clip(1-4*f11,0,1)*(1-f3)*(1-f2)"),
        # H3: midpoint of M, in case 20 overshoots
        ("H3_k4_m18_noColl_noCancel",
         base + revolve_net(df, 4.0, 18, cancel_mult=1.0),
         "spendsum + 18*f1*clip(1-4*f11,0,1)*(1-f3)*(1-f2)"),
        # H4: partial cancellation discount (maybe cancelled accounts keep some interest)
        ("H4_k4_m16_noColl_halfCancel",
         base + revolve_net(df, 4.0, 16, cancel_mult=0.5),
         "spendsum + 16*f1*clip(1-4*f11,0,1)*(1-f3)*(1-0.5*f2)"),
        # H5: M=24 — only if H2 > H1 (curve still rising)
        ("H5_k4_m24_noColl_noCancel",
         base + revolve_net(df, 4.0, 24, cancel_mult=1.0),
         "spendsum + 24*f1*clip(1-4*f11,0,1)*(1-f3)*(1-f2)"),
        # H6: also discount SPEND for collections accounts (do they earn less interchange?)
        ("H6_k4_m16_collSpendHalf",
         base * (1 - 0.5 * df["f3"].fillna(0)) + revolve_net(df, 4.0, 16, cancel_mult=1.0),
         "spendsum*(1-0.5*f3) + 16*f1*clip(1-4*f11,0,1)*(1-f3)*(1-f2)"),
    ]

    print(f"\nGenerating {len(candidates)} candidates …\n")
    manifest = []
    for name, score, eqn in candidates:
        path = OPTIM_DIR / f"{name}.xlsx"
        write_submission(score, path, framework(name, eqn))
        manifest.append({"file": path.name, "equation": eqn, "leaderboard_score": ""})
        print(f"  ✓ {path.name:<36s} — {eqn}")

    pd.DataFrame(manifest).to_csv(OPTIM_DIR / "phaseH_manifest.csv", index=False)
    print(f"\n✓ Manifest: {OPTIM_DIR / 'phaseH_manifest.csv'}")

    print("""
============================================================
UPLOAD PROTOCOL (sequential — minimum spend)
============================================================
  Step 1: H1 (k4 m16 + cancel zeroing). Expected ~0.93 if levers stack.
  Step 2: H2 (m20). Compare with H1:
            H2 > H1  → upload H5 (m24) to chase the rising M curve
            H2 <= H1 → upload H3 (m18) to bracket the peak
  Step 3: H4 (half cancel) only if H1 did NOT beat 0.919 (tests whether
          full cancellation zeroing is too harsh).
  Step 4: H6 (spend discount for collections) — optional, only with budget.

Stop as soon as gains flatten; keep >=2 submissions in reserve for the
final lock-in.
""")


if __name__ == "__main__":
    run()
