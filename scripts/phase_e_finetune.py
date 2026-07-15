"""
Phase E — Fine-tune the winning raw-dollar formula
==================================================
Phase D winner: spend_sum + 8*f1 = 0.845 (f17 and rewards dropped).

This phase:
  1. Fine-searches the revolve multiplier (6,7,9,10,11) around the ×8 peak.
  2. Tests RISK-ADJUSTED revolve  f1*(1-f11)  — the most promising lever to
     push past 0.85, since revolve now dominates and interest income should be
     discounted by default probability.
  3. Tests hard collections/risk dollar penalties at the boundary.

Run:
    source .venv/bin/activate
    python scripts/phase_e_finetune.py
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


def val(df: pd.DataFrame, feat: str) -> pd.Series:
    return df[feat].clip(lower=0).fillna(0.0)


def spend_sum(df: pd.DataFrame, include_f5: bool = True) -> pd.Series:
    cols = SPEND_ALL if include_f5 else [c for c in SPEND_ALL if c != "f5"]
    total = pd.Series(0.0, index=df.index)
    for c in cols:
        total += val(df, c)
    return total


def risk_adj_revolve(df: pd.DataFrame) -> pd.Series:
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    return f1 * (1.0 - f11)


def framework(name: str, eqn: str) -> dict:
    return {
        "Variables Used": f"Spend-dollar categories + revolve balance (f1), optionally risk-adjusted by f11. Candidate '{name}'.",
        "Profitability Equation": eqn,
        "Prediction Logic": "Customers ranked by raw-dollar profitability score; top 20% predicted most profitable.",
        "Variable Selection Logic": "Leaderboard search (Phases A–D) established spend dollars + revolve as the dominant drivers; lend line and rewards were empirically dropped. This phase tunes the revolve multiplier and tests risk-adjustment of interest income.",
        "Coefficient/Weight Derivation": "Revolve multiplier fine-searched around the ×8 leaderboard peak; risk adjustment applies expected-loss discount (1 - f11) to interest income.",
        "Feature Transformations": "Raw dollars: negatives clipped to 0, missing spend → 0; f11 clipped to [0,1] and mean-imputed. Revolve interest optionally scaled by (1 - default risk).",
        "Business Logic": "Issuer profit ≈ interchange on spend + net interest on revolving balances. Interest income is discounted by default probability (f11) to reflect expected credit loss.",
        "Assumptions": "1. Linear dollar target. 2. Interest income scales with revolve balance, net of default risk. 3. Public-LB generalises to private.",
        "Validation Approach": "Fine grid around the 0.845 peak; retain the most robust economically-coherent formula for the final private-LB submission.",
    }


def write_submission(score: pd.Series, path: Path, fw: dict) -> None:
    score_map = pd.Series(score.values, index=load_ids())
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


_IDS = None
def load_ids():
    global _IDS
    return _IDS


def run() -> None:
    global _IDS
    print("=" * 60)
    print("PHASE E — Fine-tuning around spend_sum + 8*f1 (0.845)")
    print("=" * 60)
    df = load_data(use_cache=True)
    _IDS = df["id"].values

    base = spend_sum(df, include_f5=True)
    base_nof5 = spend_sum(df, include_f5=False)
    f1 = val(df, "f1")
    radj = risk_adj_revolve(df)
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    f3 = df["f3"].fillna(0)

    candidates = []

    # Revolve multiplier fine search
    for a in [6.0, 7.0, 9.0, 10.0, 11.0]:
        candidates.append((f"E_spend+{int(a)}f1", base + a * f1,
                           f"spendsum + {a}*f1"))

    # Best mult, drop f5
    candidates.append(("E_catsum+9f1", base_nof5 + 9.0 * f1,
                       "catsum(no f5) + 9*f1"))

    # Risk-adjusted revolve at several multipliers
    for a in [8.0, 10.0, 12.0]:
        candidates.append((f"E_spend+{int(a)}radj", base + a * radj,
                           f"spendsum + {a}*f1*(1-f11)"))

    # Collections hard penalty on top of best
    candidates.append(("E_spend+8f1_minus_f3pen", base + 8.0 * f1 - 50000.0 * f3,
                       "spendsum + 8*f1 - 50000*f3 (collections penalty)"))

    # Risk dollar penalty
    candidates.append(("E_spend+8f1_minus_riskpen", base + 8.0 * f1 - 30000.0 * f11,
                       "spendsum + 8*f1 - 30000*f11 (risk penalty)"))

    print(f"\nGenerating {len(candidates)} fine-tune candidates …\n")
    manifest = []
    for name, score, eqn in candidates:
        path = OPTIM_DIR / f"{name}.xlsx"
        write_submission(score, path, framework(name, eqn))
        manifest.append({"file": path.name, "equation": eqn, "leaderboard_score": ""})
        print(f"  ✓ {path.name:<32s} — {eqn}")

    man = pd.DataFrame(manifest)
    man_path = OPTIM_DIR / "phaseE_manifest.csv"
    man.to_csv(man_path, index=False)
    print(f"\n✓ Manifest: {man_path}")

    print("\n" + "=" * 60)
    print("UPLOAD ORDER")
    print("=" * 60)
    print("""
  1. E_spend+9f1, E_spend+10f1, E_spend+7f1, E_spend+6f1, E_spend+11f1
       → pin the exact revolve peak (we have 8=0.845, 12=0.841)
  2. E_spend+8radj / +10radj / +12radj
       → does risk-adjusting revolve beat 0.845? (most promising)
  3. E_spend+8f1_minus_f3pen, _minus_riskpen
       → do hard risk penalties sharpen the boundary?
  4. E_catsum+9f1  → drop f5 at the tuned multiplier

Record scores in phaseE_manifest.csv and report back. If risk-adjusted
revolve wins, I'll fine-tune the risk discount next toward 0.90.
""")


if __name__ == "__main__":
    run()
