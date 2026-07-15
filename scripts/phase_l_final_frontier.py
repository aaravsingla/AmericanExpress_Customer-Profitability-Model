"""
Phase L — Final frontier: benefit-usage dollars + tier bonus + interactions
============================================================================
CORRECTION FIRST: Phase K's "f5 scale mismatch for missing-category block" was
INVESTIGATED FURTHER AND REFUTED. f5's distribution is nearly identical between
the missing-category (median $2,134) and has-category (median $2,177) blocks -
same shape, same $13,596 cap. It is NOT mis-scaled. Deeper check: even in the
COLLECTIONS-CLEAN population, the missing-category block is lower on every
relationship-depth marker (f1, f4, f12, f13, f17, f19) - it is a genuinely
lower-engagement customer archetype, not a scale artifact. K1-K3 (aggressive f5
boosts) were NOT uploaded to avoid promoting real low-value customers.

This phase redirects the extra budget to two genuinely untested hypotheses:

  1. Benefit-usage dollar amounts (f14 airline credit used $0-200, f16
     entertainment credit used $0-64) have NEVER been tested in value-space.
     Per the established "cost features are positive signals" rule (V5's
     mistake, confirmed by every probe since), these likely mark premium
     customers and should ADD to the score, not subtract.

  2. Tier/threshold bonus: a cliff/non-linear reward for the top spend decile,
     testing whether Amex's real profitability function has a premium-tier
     jump rather than being purely linear in spend.

  3. Phase J interaction terms (spend x revolve) - carried over, still queued.

All candidates keep the proven revolve term fixed: 16*f1*clip(1-4*f11,0,1)*(1-f3)
Baseline to beat: 0.919 (G_k4.0_m16_noColl).

Run:
    source .venv/bin/activate
    python scripts/phase_l_final_frontier.py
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


def base_spend(df):
    return val(df, "f5") + sum(val(df, c) for c in CATS)


def revolve_opt(df):
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    return 16.0 * f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * (1 - df["f3"].fillna(0))


def framework(name, eqn):
    return {
        "Variables Used": f"Spend-dollar categories (f5-f10), risk-discounted net interest on revolving balance (f1,f11,f3), plus benefit-usage credits and/or non-linear spend structure. Candidate '{name}'.",
        "Profitability Equation": eqn,
        "Prediction Logic": "Customers ranked by modelled raw-dollar net profitability; top 20% predicted most profitable.",
        "Variable Selection Logic": "Benefit credits used (airline fee credit, entertainment credit) mark active premium cardholders and are added as positive signal, consistent with the established finding that redemption-type features are positive markers, not cost deductions. A tier bonus tests whether top-decile spenders are disproportionately profitable (premium segment cliff effect).",
        "Coefficient/Weight Derivation": "Revolve term fixed at its validated optimum. Benefit-credit and tier-bonus weights calibrated on the public leaderboard.",
        "Feature Transformations": "Raw dollars; negatives clipped to 0; missing values ->0; f11 clipped [0,1] mean-imputed; revolve scaled by clip(1-4*f11,0,1)*(1-f3); optional tier bonus applied above the 90th/95th percentile of base spend.",
        "Business Logic": "Issuer profit = interchange on spend + net interest on revolving balances of active accounts + engagement signal from premium benefit utilisation (active users of airline/entertainment credits are high-value, low-churn premium cardholders).",
        "Assumptions": "1. Benefit-credit usage is a positive value marker, not a net cost. 2. A premium-tier cliff may exist in the true profitability function. 3. Public LB generalises to private split.",
        "Validation Approach": "Each new term tested individually against the frozen 0.919 baseline; retained only if it clearly improves and remains economically interpretable.",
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
    print("PHASE L — Benefit dollars + tier bonus + interactions")
    print("(baseline to beat = 0.919)")
    print("=" * 60)
    df = load_data(use_cache=True)
    _IDS = df["id"].values

    spend = base_spend(df)
    rev = revolve_opt(df)
    baseline = spend + rev

    f14 = val(df, "f14")   # airline credit used, $0-200
    f16 = val(df, "f16")   # entertainment credit used, $0-64
    f13 = val(df, "f13")   # lounge access count, 0-3
    f15 = val(df, "f15")   # cab benefit usage count, 0-11

    # Tier bonus: reward spend above its own 90th percentile (premium cliff)
    p90 = spend[spend > 0].quantile(0.90)
    p95 = spend[spend > 0].quantile(0.95)
    tier_bonus_90 = np.where(spend > p90, spend - p90, 0.0)
    tier_bonus_95 = np.where(spend > p95, spend - p95, 0.0)

    candidates = [
        # L1: benefit credits (real dollar amounts) added at face value
        ("L1_benefit_credits",
         baseline + 20.0 * (f14 + f16),
         "spendsum + rev_opt + 20*(f14+f16) [airline+entertainment credits]"),
        # L2: benefit credits, lighter weight
        ("L2_benefit_credits_light",
         baseline + 5.0 * (f14 + f16),
         "spendsum + rev_opt + 5*(f14+f16)"),
        # L3: all benefit signals combined (credits + usage counts, scaled)
        ("L3_all_benefits",
         baseline + 10.0 * (f14 + f16) + 500.0 * f13 + 200.0 * f15,
         "spendsum + rev_opt + 10*(f14+f16) + 500*f13 + 200*f15"),
        # L4: tier bonus at p90, doubling marginal spend above it
        ("L4_tier_bonus_p90",
         baseline + 1.0 * tier_bonus_90,
         "spendsum + rev_opt + (spend - p90) for spend>p90  [premium cliff]"),
        # L5: tier bonus at p95, stronger
        ("L5_tier_bonus_p95_2x",
         baseline + 2.0 * tier_bonus_95,
         "spendsum + rev_opt + 2*(spend - p95) for spend>p95"),
    ]

    print(f"\nGenerating {len(candidates)} candidates …\n")
    manifest = []
    for name, score, eqn in candidates:
        path = OPTIM_DIR / f"{name}.xlsx"
        write_submission(score, path, framework(name, eqn))
        manifest.append({"file": path.name, "equation": eqn, "leaderboard_score": ""})
        print(f"  ✓ {path.name:<28s} — {eqn}")

    pd.DataFrame(manifest).to_csv(OPTIM_DIR / "phaseL_manifest.csv", index=False)
    print(f"\n✓ Manifest: {OPTIM_DIR / 'phaseL_manifest.csv'}")

    print("""
============================================================
UPLOAD PROTOCOL (baseline to beat = 0.919)
============================================================
  Step 1: L2 (light benefit credits) and L4 (tier bonus p90) — cheapest,
          most interpretable tests. Upload both.
            L2 > 0.919 -> upload L1 (stronger weight) or L3 (all benefits)
            L4 > 0.919 -> upload L5 (stronger tier bonus)
  Step 2: whichever direction helped, do ONE more bracketing step.
  Step 3: if available, also try Phase J (interaction terms, already built)
          — J1_interaction_light first.

  If nothing beats 0.919 after ~6-8 tries, STOP. Lock in
  G_k4.0_m16_noColl.xlsx (0.919) as the final submission — further public-LB
  search risks overfitting the public 70% and hurting the private 30%.
""")


if __name__ == "__main__":
    run()
