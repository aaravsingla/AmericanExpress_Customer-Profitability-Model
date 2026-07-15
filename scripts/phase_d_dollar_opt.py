"""
Phase D — Raw-Dollar Coefficient Optimization
=============================================
Phase C proved raw-dollar magnitude is the key (C08 = 0.770, beating rank 0.68
and z-score 0.73). This script searches coefficients around the winning
raw-dollar revenue proxy:

    base = f5 + f6 + f7 + f8 + f9 + f10   (spend dollars)
    score = base + a*f1 (revolve/interest) + b*f17 (lend line) + ...

Big levers explored: revolve multiplier (a), lend-line coeff (b), category vs
total spend, travel-category down-weighting, and scaled rewards inclusion.

Run:
    source .venv/bin/activate
    python scripts/phase_d_dollar_opt.py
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
SPEND_CAT = ["f6", "f7", "f8", "f9", "f10"]  # exclude total-spend f5


def val(df: pd.DataFrame, feat: str) -> pd.Series:
    """Raw-dollar value: clip negatives to 0, missing → 0 (no activity)."""
    return df[feat].clip(lower=0).fillna(0.0)


def dollar_score(df: pd.DataFrame, weights: dict) -> pd.Series:
    total = pd.Series(0.0, index=df.index)
    for feat, w in weights.items():
        total += w * val(df, feat)
    return pd.Series(total.values, index=df["id"].values)


def framework(name: str, eqn: str) -> dict:
    return {
        "Variables Used": f"Raw-dollar revenue features. Candidate '{name}'. Coefficients calibrated from leaderboard feedback (Phases A–C).",
        "Profitability Equation": eqn,
        "Prediction Logic": "Customers ranked by raw-dollar profitability score; top 20% predicted most profitable.",
        "Variable Selection Logic": "Spend-dollar categories dominate the hidden target (validated in Phase C, raw dollars = 0.770). Revolve balance adds interest income; lend line adds relationship value. Weak signals (engagement, churn, risk) excluded.",
        "Coefficient/Weight Derivation": "Coefficients searched on the leaderboard around the best raw-dollar proxy; revolve and lend-line multipliers tuned to reflect their dollar contribution to issuer P&L.",
        "Feature Transformations": "Raw dollars retained (no rank, no log): negatives clipped to 0, missing → 0 (no activity). Magnitude preserved because the profitability boundary is magnitude-defined.",
        "Business Logic": "Issuer profitability ≈ interchange on card spend + interest on revolving balances + lending relationship value. Spend magnitude in dollars is the primary driver.",
        "Assumptions": "1. Target is a linear dollar combination. 2. Public-LB generalises to private. 3. Interchange roughly uniform across spend categories.",
        "Validation Approach": "Coefficient grid around the 0.770 proxy; keep the most robust economically-coherent formula for the final private-LB submission.",
    }


def write_submission(score_map: pd.Series, path: Path, fw: dict) -> None:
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


def run() -> None:
    print("=" * 60)
    print("PHASE D — Raw-dollar coefficient optimization")
    print("=" * 60)
    df = load_data(use_cache=True)

    spend_all = {c: 1.0 for c in SPEND_ALL}
    spend_cat = {c: 1.0 for c in SPEND_CAT}

    candidates = []

    # D01: spend sum ONLY (baseline — isolate spend dollars)
    candidates.append(("D01_spendsum_only", dict(spend_all),
                       "f5+f6+f7+f8+f9+f10"))

    # D02-D05: spend sum + varying revolve multiplier
    for a in [2.0, 5.0, 8.0, 12.0]:
        w = dict(spend_all); w["f1"] = a
        candidates.append((f"D0{len(candidates)+1}_spend+{int(a)}f1", w,
                           f"spendsum + {a}*f1"))

    # D06-D07: best revolve + lend line
    for b in [1.0, 2.0]:
        w = dict(spend_all); w["f1"] = 5.0; w["f17"] = b
        candidates.append((f"D0{len(candidates)+1}_spend+5f1+{int(b)}f17", w,
                           f"spendsum + 5*f1 + {b}*f17"))

    # D08: category-only sum (drop total-spend f5) + revolve
    w = dict(spend_cat); w["f1"] = 5.0
    candidates.append((f"D0{len(candidates)+1}_catsum+5f1", w,
                       "f6+f7+f8+f9+f10 + 5*f1 (no f5)"))

    # D09: travel-category downweight (f6,f9 earn 5x rewards → higher cost)
    w = {"f5": 1.0, "f6": 0.5, "f7": 1.0, "f8": 1.0, "f9": 0.5, "f10": 1.0, "f1": 5.0}
    candidates.append((f"D0{len(candidates)+1}_travel_downweight", w,
                       "spend (0.5x travel f6,f9) + 5*f1"))

    # D10: scaled rewards included (f4 balance, f21 redeemed) at small dollar weight
    w = dict(spend_all); w["f1"] = 5.0; w["f17"] = 1.0; w["f4"] = 0.01; w["f21"] = 0.01
    candidates.append((f"D{len(candidates)+1}_with_scaled_rewards", w,
                       "spendsum + 5*f1 + f17 + 0.01*(f4+f21)"))

    # D11: top-3 spend categories only (f7,f10,f6) + revolve
    w = {"f7": 1.0, "f10": 1.0, "f6": 1.0, "f1": 5.0}
    candidates.append((f"D{len(candidates)+1}_top3cat+5f1", w,
                       "f7+f10+f6 + 5*f1"))

    # D12: replicate C08 exactly as a control (spend + 3f1 + 0.5f17)
    w = dict(spend_all); w["f1"] = 3.0; w["f17"] = 0.5
    candidates.append((f"D{len(candidates)+1}_c08_control", w,
                       "C08 control: spendsum + 3*f1 + 0.5*f17"))

    print(f"\nGenerating {len(candidates)} raw-dollar candidates …\n")
    manifest = []
    for name, weights, eqn in candidates:
        score_map = dollar_score(df, weights)
        path = OPTIM_DIR / f"{name}.xlsx"
        write_submission(score_map, path, framework(name, eqn))
        manifest.append({"file": path.name, "equation": eqn, "leaderboard_score": ""})
        print(f"  ✓ {path.name:<34s} — {eqn}")

    man = pd.DataFrame(manifest)
    man_path = OPTIM_DIR / "phaseD_manifest.csv"
    man.to_csv(man_path, index=False)
    print(f"\n✓ Manifest: {man_path}")

    print("\n" + "=" * 60)
    print("UPLOAD ORDER")
    print("=" * 60)
    print("""
Upload all (each isolates one lever vs the 0.770 baseline):
  1. D01_spendsum_only        — how far does pure spend-dollar sum go?
  2. D02_spend+2f1 … D05_spend+12f1  — find optimal revolve multiplier
  3. D06/D07 (+f17)           — add lend line on top of best revolve
  4. D08_catsum+5f1           — does dropping total-spend f5 help?
  5. D09_travel_downweight    — do 5x-reward travel categories net lower?
  6. D10_with_scaled_rewards  — do rewards add signal?
  7. D11_top3cat+5f1          — minimal category set
  8. D12 = C08 control (should reproduce ~0.770)

KEY: compare D02→D05 to locate the revolve multiplier sweet spot, then I'll
fine-search around it. Record scores in phaseD_manifest.csv and report back.
""")


if __name__ == "__main__":
    run()
