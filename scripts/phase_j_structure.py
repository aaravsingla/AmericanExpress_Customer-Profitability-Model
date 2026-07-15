"""
Phase J — Structural gambles (optional last attempt beyond 0.919)
=================================================================
The additive model spendsum + 16*f1*clip(1-4*f11)*(1-f3) is saturated at 0.919.
Every additive lever (revolve k/M, collections, cancellation, spend mix) is at
its optimum. The only untried thing is NON-ADDITIVE structure.

These are LOW-EV gambles. 0.919 (G_k4_m16_noColl) remains the guaranteed
fallback. Upload at most 3; stop immediately if the first doesn't beat 0.919.

Ideas:
  J1 interaction — reward customers who BOTH spend and revolve (premium archetype).
  J2 power-tail on spend — stretch the big-spender tail (raw>log suggests
     less compression helps; p>1 amplifies large dollars).
  J3 power-tail on the revolve term.

Run:
    source .venv/bin/activate
    python scripts/phase_j_structure.py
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


def revolve_opt(df):
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    return f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * (1 - df["f3"].fillna(0))


def framework(name, eqn):
    return {
        "Variables Used": f"Spend-dollar categories (f5-f10) and risk-discounted net interest on revolving balance (f1, f11, f3), with a non-additive interaction/power term. Candidate '{name}'.",
        "Profitability Equation": eqn,
        "Prediction Logic": "Customers ranked by modelled raw-dollar profitability; top 20% predicted most profitable.",
        "Variable Selection Logic": "Base = interchange on spend + risk-discounted net interest (collections-zeroed). The extra term captures the premium archetype of customers who both spend heavily and revolve.",
        "Coefficient/Weight Derivation": "Base revolve term fixed at its optimum (M=16, k=4, collections-zeroed); interaction/power coefficient tuned on the public leaderboard.",
        "Feature Transformations": "Raw dollars; negatives clipped to 0; missing spend->0; f11 clipped [0,1] mean-imputed; optional power/interaction on the spend and revolve blocks.",
        "Business Logic": "The most profitable cardholders combine high interchange spend with revolving interest income; a multiplicative interaction rewards that combination beyond a purely additive sum.",
        "Assumptions": "1. Raw-dollar profit target. 2. Spend-revolve interaction adds signal at the top-20% boundary. 3. Public LB generalises to private split.",
        "Validation Approach": "Single structural change at a time vs the 0.919 additive baseline; retained only if it clearly improves and remains economically interpretable.",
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
    print("PHASE J — Structural gambles (baseline to beat = 0.919)")
    print("=" * 60)
    df = load_data(use_cache=True)
    _IDS = df["id"].values

    base_spend = spend_sum(df)
    rev_unit = revolve_opt(df)          # f1*clip(1-4f11)*(1-f3), no multiplier
    rev16 = 16.0 * rev_unit             # the 0.919 revolve term

    # Interaction scale: normalise so the interaction is comparable to the
    # additive terms (use medians of the positive parts).
    s_scale = base_spend[base_spend > 0].median()
    r_scale = rev_unit[rev_unit > 0].median()
    interaction = (base_spend / s_scale) * (rev_unit / r_scale)  # dimensionless
    # put interaction back on a dollar-ish scale via spend median
    interaction_dollars = interaction * s_scale

    candidates = [
        # J1: additive optimum + modest spend*revolve interaction
        ("J1_interaction_light",
         base_spend + rev16 + 0.5 * interaction_dollars,
         "spendsum + 16*rev + 0.5*(spend_norm*rev_norm)*spend_med"),
        # J2: additive optimum + stronger interaction
        ("J2_interaction_strong",
         base_spend + rev16 + 1.5 * interaction_dollars,
         "spendsum + 16*rev + 1.5*(spend_norm*rev_norm)*spend_med"),
        # J3: mild power-tail on spend (amplify big spenders), revolve recalibrated
        ("J3_spend_pow1.1",
         np.power(base_spend, 1.10) / np.power(s_scale, 0.10) + rev16,
         "spendsum^1.1 (scaled) + 16*rev"),
    ]

    print(f"\nGenerating {len(candidates)} candidates …\n")
    manifest = []
    for name, score, eqn in candidates:
        path = OPTIM_DIR / f"{name}.xlsx"
        write_submission(score, path, framework(name, eqn))
        manifest.append({"file": path.name, "equation": eqn, "leaderboard_score": ""})
        print(f"  ✓ {path.name:<26s} — {eqn}")

    pd.DataFrame(manifest).to_csv(OPTIM_DIR / "phaseJ_manifest.csv", index=False)
    print(f"\n✓ Manifest: {OPTIM_DIR / 'phaseJ_manifest.csv'}")

    print("""
============================================================
UPLOAD PROTOCOL (optional — 0.919 stays as fallback)
============================================================
  Upload J1 first. If J1 <= 0.919, STOP — structure adds nothing, submit
  G_k4_m16_noColl (0.919) as final.
  If J1 > 0.919, upload J2 (stronger interaction) and J3 (power tail).

  Do NOT chase further if these plateau; protect the private-LB by
  submitting the economically-coherent 0.919 formula.
""")


if __name__ == "__main__":
    run()
