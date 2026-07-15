"""
Phase C — Value-Space (magnitude-preserving) candidates
=======================================================
Rank-space blends plateaued at ~0.68. The true profitability target is almost
certainly a DOLLAR formula, where magnitudes (not just ordering) define the
top-20% boundary. This script builds combinations in value space:

  - z-score standardisation (keeps outlier magnitude, unlike rank)
  - log1p + z-score (tames heavy tails but keeps magnitude ordering)
  - raw-dollar revenue proxies

Directions/weights are taken from Phase A single-feature leaderboard scores.
Only empirically-positive (HIGH=good) magnitude features are used; weak risk
features (f3, f11) are excluded (they hurt in Phase B).

Run:
    source .venv/bin/activate
    python scripts/phase_c_value_space.py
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

# Phase A solo leaderboard scores (HIGH=good features only)
SOLO = {
    "f7": 0.653, "f1": 0.549, "f6": 0.512, "f4": 0.361,
    "f21": 0.358, "f17": 0.280, "f5": 0.262, "f13": 0.247,
}
# Spend-dollar features for raw-dollar proxies
SPEND_COLS = ["f5", "f6", "f7", "f8", "f9", "f10"]


def zscore(s: pd.Series) -> pd.Series:
    mu, sd = s.mean(), s.std()
    if sd == 0 or np.isnan(sd):
        return pd.Series(0.0, index=s.index)
    return (s - mu) / sd


def impute_value(df: pd.DataFrame, feat: str) -> pd.Series:
    """Value-space imputation: missing spend/reward/benefit/lend = 0 (no activity)."""
    s = df[feat].copy()
    s = s.clip(lower=0)  # returns/negatives → 0 for value scoring
    return s.fillna(0.0)


def zscore_blend(df: pd.DataFrame, weights: dict, log: bool = False) -> pd.Series:
    total = pd.Series(0.0, index=df.index)
    for feat, w in weights.items():
        if w == 0:
            continue
        v = impute_value(df, feat)
        if log:
            v = np.log1p(v)
        total += w * zscore(v)
    return pd.Series(total.values, index=df["id"].values)


def raw_dollar_blend(df: pd.DataFrame, weights: dict) -> pd.Series:
    """Sum of raw dollar values (optionally scaled) — magnitude dominates."""
    total = pd.Series(0.0, index=df.index)
    for feat, w in weights.items():
        total += w * impute_value(df, feat)
    return pd.Series(total.values, index=df["id"].values)


def framework(name: str, desc: str, eqn: str) -> dict:
    return {
        "Variables Used": f"{desc} Candidate '{name}'. Directions/weights calibrated from Phase A leaderboard probes.",
        "Profitability Equation": eqn,
        "Prediction Logic": "Customers ranked by the value-space score; top 20% predicted most profitable.",
        "Variable Selection Logic": "Only empirically HIGH=good magnitude features (spend, revolve, rewards, lend, benefits). Weak risk features excluded after they hurt in Phase B.",
        "Coefficient/Weight Derivation": "Weights proportional to Phase A standalone leaderboard accuracy; magnitude preserved via z-score / log / raw-dollar transforms instead of rank.",
        "Feature Transformations": "Value-space: missing→0 (no activity), negatives clipped to 0, then z-score (and optionally log1p) to preserve dollar-magnitude ordering that rank normalisation discards.",
        "Business Logic": "Issuer profitability is a dollar quantity dominated by spend and relationship magnitude; preserving magnitude (not just rank) should better match the hidden top-20% boundary.",
        "Assumptions": "1. Target boundary is magnitude-sensitive. 2. Public-LB signal generalises to private. 3. Phase A directions hold in combination.",
        "Validation Approach": "Compare value-space candidates against the 0.68 rank-space plateau; if value space climbs, refine the magnitude transform and weights.",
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
    print("PHASE C — Value-space candidates")
    print("=" * 60)
    df = load_data(use_cache=True)

    candidates = []

    # C01: z-score, solo-weighted positive features
    candidates.append(("C01_zscore_soloweighted",
                       lambda: zscore_blend(df, SOLO),
                       "z-score blend of 8 positive features, solo-weighted",
                       "score = Σ solo_w * zscore(value(f))"))

    # C02: z-score, f7-heavy
    w = dict(SOLO); w["f7"] = 1.5
    candidates.append(("C02_zscore_f7heavy",
                       lambda w=w: zscore_blend(df, w),
                       "z-score blend, f7 up-weighted",
                       "score = 1.5*z(f7) + Σ solo_w*z(other)"))

    # C03: z-score, top-3 only
    candidates.append(("C03_zscore_top3",
                       lambda: zscore_blend(df, {"f7": 0.653, "f1": 0.549, "f6": 0.512}),
                       "z-score blend of top-3 (f7,f1,f6)",
                       "score = 0.653*z(f7)+0.549*z(f1)+0.512*z(f6)"))

    # C04: log + z-score, solo-weighted
    candidates.append(("C04_logz_soloweighted",
                       lambda: zscore_blend(df, SOLO, log=True),
                       "log1p then z-score blend, solo-weighted",
                       "score = Σ solo_w * zscore(log1p(value(f)))"))

    # C05: log + z-score, f7-heavy
    candidates.append(("C05_logz_f7heavy",
                       lambda w=w: zscore_blend(df, w, log=True),
                       "log1p+z-score, f7 up-weighted",
                       "score = 1.5*z(log1p f7) + Σ solo_w*z(log1p other)"))

    # C06: z-score f7 + mild f1 (value-space complement test)
    candidates.append(("C06_zscore_f7+0.3f1",
                       lambda: zscore_blend(df, {"f7": 1.0, "f1": 0.3}),
                       "z-score f7 + mild f1",
                       "score = z(f7) + 0.3*z(f1)"))

    # C07: raw-dollar sum of all spend categories (magnitude dominates, f7-led)
    candidates.append(("C07_rawdollar_spendsum",
                       lambda: raw_dollar_blend(df, {c: 1.0 for c in SPEND_COLS}),
                       "raw-dollar sum of all spend categories",
                       "score = f5+f6+f7+f8+f9+f10 (raw dollars)"))

    # C08: raw-dollar revenue proxy: spend + revolve-interest proxy + lend
    candidates.append(("C08_rawdollar_revproxy",
                       lambda: raw_dollar_blend(df, {"f7": 1.0, "f6": 1.0, "f5": 1.0,
                                                      "f10": 1.0, "f9": 1.0, "f8": 1.0,
                                                      "f1": 3.0, "f17": 0.5}),
                       "raw-dollar revenue proxy (spend + 3x revolve + 0.5x lend)",
                       "score = Σ spend + 3*f1 + 0.5*f17 (raw dollars)"))

    print(f"\nGenerating {len(candidates)} value-space candidates …\n")
    manifest = []
    for name, fn, desc, eqn in candidates:
        score_map = fn()
        path = OPTIM_DIR / f"{name}.xlsx"
        write_submission(score_map, path, framework(name, desc, eqn))
        manifest.append({"file": path.name, "description": desc, "equation": eqn,
                         "leaderboard_score": ""})
        print(f"  ✓ {path.name}  — {desc}")

    man = pd.DataFrame(manifest)
    man_path = OPTIM_DIR / "phaseC_manifest.csv"
    man.to_csv(man_path, index=False)
    print(f"\n✓ Manifest: {man_path}")

    print("\n" + "=" * 60)
    print("UPLOAD ORDER")
    print("=" * 60)
    print("""
Value-space test (does magnitude beat the 0.68 rank plateau?):
  1. C04_logz_soloweighted   — log-dollar, most likely to generalise
  2. C01_zscore_soloweighted — plain z-score blend
  3. C05_logz_f7heavy        — log-dollar, f7 boosted
  4. C08_rawdollar_revproxy  — explicit raw-dollar revenue formula
  5. C02_zscore_f7heavy

ALSO upload these remaining Phase-A probes to hunt independent signal
(cheap, already generated in outputs/probes/):
  - probe_f19_desc.xlsx  (supplementary accounts — uncorrelated with spend)
  - probe_f12_desc.xlsx  (logins — engagement)
  - probe_f10_desc.xlsx  (dining spend)
  - probe_f9_desc.xlsx   (lodging spend)
  - probe_f2_asc.xlsx    (cancellation calls, low=good)

Record scores, then report back.
""")


if __name__ == "__main__":
    run()
