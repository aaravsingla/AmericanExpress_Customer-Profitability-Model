"""
Phase O — Full feature re-scan probe batch (push toward 0.93)
=============================================================
Step-back re-scan of all 23 features found genuinely UNTESTED levers:
  - f8 (entertainment spend): in the model but NEVER probed solo.
  - f20 (active charge cards, 1-2): relationship depth, NEVER tested.
  - Revolve SHAPE: we only ever used raw f1 (linear). Interest income may have
    diminishing returns (sqrt/log). Churn test moved ~20K of top-100K -> real lever.
  - f4 (rewards balance) as a lifetime-value / long-run-spend proxy: churn ~16K.
  - Utilization (f1/f17): classic credit driver, never tested (43% coverage).
  - Spend concavity, f5<->catsum reconciliation: untested functional forms.

Baseline to beat: 0.919 (spendsum + 16*f1*clip(1-4*f11)*(1-f3)).
Adoption threshold: +0.005 (>=0.924). Diagnostic solos are for learning only.

Run:
    source .venv/bin/activate
    python scripts/phase_o_feature_rescan.py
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


def framework(name, eqn, note):
    return {
        "Variables Used": f"Spend-dollar categories (f5-f10), risk-discounted net interest on revolving balance (f1,f11,f3), plus the probe term for candidate '{name}'.",
        "Profitability Equation": eqn,
        "Prediction Logic": "Customers ranked by modelled raw-dollar net profitability; top 20% predicted most profitable.",
        "Variable Selection Logic": note,
        "Coefficient/Weight Derivation": "Base model frozen at its validated optimum (spend sum + 16*f1*clip(1-4*f11)*(1-f3)); the single probe term's weight/shape is calibrated on the public leaderboard, adopted only on a clear (+0.005) gain.",
        "Feature Transformations": "Raw dollars; negatives clipped to 0 (except net-spend probe); missing->0; f11 clipped [0,1] mean-imputed; probe-specific transforms as named.",
        "Business Logic": "Issuer profit = interchange on spend + net interest on revolving balances of active accounts; the probe term tests an additional economically-motivated driver (relationship depth, lifetime value, utilization, or diminishing interest returns).",
        "Assumptions": "1. Raw-dollar profit target. 2. Collections accounts yield no net interest. 3. Public LB representative of private split; adopt only large, economically-coherent gains.",
        "Validation Approach": "One change vs the frozen 0.919 baseline; keep only if it clears the +0.005 noise-band threshold and remains interpretable.",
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
    print("PHASE O — feature re-scan batch (baseline 0.919)")
    print("=" * 60)
    df = load_data(use_cache=True)
    _IDS = df["id"].values

    catsum = sum(val(df, c) for c in CATS)
    spend = val(df, "f5") + catsum
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    nocoll = 1 - df["f3"].fillna(0)
    disc = np.clip(1.0 - 4.0 * f11, 0.0, 1.0)
    rev = 16.0 * f1 * disc * nocoll
    baseline = spend + rev

    # scale helpers so reshaped revolve terms carry comparable total dollars
    lin_sum = rev.sum()
    def scaled(term):
        t = term * disc * nocoll
        return t * (lin_sum / max(t.sum(), 1.0))

    util = (f1 / df["f17"]).replace([np.inf, -np.inf], np.nan)
    uw = np.where(df["f17"].notna() & (df["f17"] > 0), np.clip(util, 0, 3), 1.0)

    C = []
    # --- Diagnostic solo probes (learning) ---
    C.append(("O01_f8_solo", val(df, "f8"),
              "rank by f8 (entertainment spend) alone — never measured",
              "Diagnostic: standalone predictive power of entertainment spend (f8), never probed."))
    C.append(("O02_f20_solo", val(df, "f20").astype(float),
              "rank by f20 (active charge cards) alone",
              "Diagnostic: does relationship depth (number of active charge cards) predict profitability alone?"))
    # --- Revolve shape: diminishing interest returns ---
    C.append(("O03_sqrt_revolve", spend + scaled(np.sqrt(f1)),
              "spendsum + scaled*sqrt(f1)*clip(1-4f11)*(1-f3)",
              "Interest income may saturate: sqrt(f1) models diminishing returns on very large revolving balances."))
    C.append(("O04_log_revolve", spend + scaled(np.log1p(f1)),
              "spendsum + scaled*log1p(f1)*clip(1-4f11)*(1-f3)",
              "Stronger diminishing-returns shape on revolving interest (log1p)."))
    # --- Lifetime-value / engagement proxies (additive) ---
    C.append(("O05_f4_rewards_0.3", baseline + 0.3 * val(df, "f4"),
              "baseline + 0.3*f4 (rewards balance)",
              "Rewards-points balance is a proxy for accumulated lifetime spend beyond the 12m window."))
    C.append(("O06_f21_redeemed_0.3", baseline + 0.3 * val(df, "f21"),
              "baseline + 0.3*f21 (rewards redeemed)",
              "Rewards redeemed reflects active engagement and realised spend."))
    C.append(("O07_f20_depth_20k", baseline + 20000.0 * val(df, "f20"),
              "baseline + 20000*f20 (active charge cards)",
              "Each additional active charge card = deeper, stickier, more profitable relationship."))
    # --- Utilization-refined revolve ---
    C.append(("O08_util_revolve", spend + rev * (0.5 + 0.5 * uw),
              "spendsum + rev*(0.5+0.5*utilization) [util=f1/f17, neutral if no line]",
              "Credit utilization (revolve/line) is a classic driver of both interest revenue and risk."))
    # --- Functional-form tweaks on spend ---
    C.append(("O09_spend_pow0.9", np.power(spend, 0.9) * (spend.sum() ** 0.1 / (np.power(spend, 0.9).sum() ** 1)) * spend.sum() + rev,
              "spendsum^0.9 (renormalised) + rev  [diminishing interchange]",
              "Interchange margin may taper for the very largest spenders (concave spend)."))
    C.append(("O10_max_reconcile", np.maximum(catsum, 8.0 * val(df, "f5")) + rev,
              "max(catsum, 8*f5) + rev  [two-universe reconciliation]",
              "f5 and category spend are different measurement universes; take the stronger of the two as true spend."))
    # --- Interaction: premium travelers ---
    travel = val(df, "f6") + val(df, "f9")
    benefit_use = (val(df, "f14") > 0).astype(float) + (val(df, "f13") > 0).astype(float)
    C.append(("O11_travel_x_benefit", baseline + 0.15 * travel * benefit_use,
              "baseline + 0.15*(f6+f9)*(uses airline/lounge benefits)",
              "Heavy travelers who actively use travel benefits are sticky, high-margin premium cardholders (interaction, not additive)."))
    # --- Combine two most promising shape ideas (higher variance) ---
    C.append(("O12_sqrt_rev_plus_f4", spend + scaled(np.sqrt(f1)) + 0.3 * val(df, "f4"),
              "spendsum + scaled*sqrt(f1)*disc + 0.3*f4",
              "Combination: diminishing-returns revolve + rewards-balance lifetime-value proxy."))

    # fix O09 renormalisation cleanly (concave spend preserving total scale)
    p = np.power(spend, 0.9)
    C[8] = ("O09_spend_pow0.9", p * (spend.sum() / p.sum()) + rev,
            "spendsum^0.9 (renormalised to same total) + rev",
            "Interchange margin may taper for the very largest spenders (concave spend).")

    print(f"\nGenerating {len(C)} candidates …\n")
    manifest = []
    for name, score, eqn, note in C:
        if isinstance(score, pd.Series):
            s = score
        else:
            s = pd.Series(score, index=df.index)
        path = OPTIM_DIR / f"{name}.xlsx"
        write_submission(s, path, framework(name, eqn, note))
        manifest.append({"file": path.name, "equation": eqn, "leaderboard_score": ""})
        print(f"  ✓ {path.name:<24s} — {eqn}")

    pd.DataFrame(manifest).to_csv(OPTIM_DIR / "phaseO_manifest.csv", index=False)
    print(f"\n✓ Manifest: {OPTIM_DIR / 'phaseO_manifest.csv'}")


if __name__ == "__main__":
    run()
