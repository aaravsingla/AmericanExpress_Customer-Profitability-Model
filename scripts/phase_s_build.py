"""
Phase S — 3 diverse boundary probes (honest long-shots) + robust ensemble
==========================================================================
Evidence says spend+risk-adj-revolve is the only robust signal (a free GBM
rediscovered it; unit-economics and segmentation refuted offline). These 3
files are DIRECTIONAL PROBES: each perturbs the 0.919 boundary in a different,
economically-narratable way, so the leaderboard tells us which way (if any)
the true boundary leans. They are NOT expected to guarantee 0.93.

  S1  rewards/engagement tilt : rewards features (f4,f21) are the ONLY ones with
      independent solo signal (0.36, spend-corr ~0.2-0.3). Added at a SMALL,
      bounded weight so they only reshape the boundary (prior big-weight adds
      O05/O06 hurt; this tests whether a light touch is complementary).
  S2  lend-capacity tilt      : f17 lend line = future interest capacity, a
      distinct (relationship) family; small bounded weight.
  S3  diversity consensus     : rank-average of the 0.919 model + tied (k,M)
      variants + S1 + S2. The private-30%-robust hedge.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import warnings, numpy as np, pandas as pd, openpyxl
from openpyxl.styles import Alignment
warnings.filterwarnings("ignore")
from src.load import load_data

TEMPLATE = ROOT / "data" / "campus_challenge_r1_submission_template.xlsx"
OUT = ROOT / "outputs" / "optimized"
CATS = ["f6", "f7", "f8", "f9", "f10"]
TOPN = 100_000
val = lambda df, f: df[f].clip(lower=0).fillna(0.0)
topmask = lambda s: s.rank(ascending=False, method="first") <= TOPN
_IDS = None

def norm_p95(x):
    p95 = np.percentile(x[x > 0], 95) if (x > 0).any() else 1.0
    return (x / (p95 + 1e-9)).clip(0, 3)

def write_submission(score, path, fw):
    sm = pd.Series(np.asarray(score), index=_IDS)
    wb = openpyxl.load_workbook(str(TEMPLATE))
    ws = wb["Predictions"]
    for r in range(2, ws.max_row + 1):
        cid = ws.cell(row=r, column=1).value
        if cid is not None:
            ws.cell(row=r, column=2).value = round(float(sm[cid]), 4)
    wsf = wb["Profitability Framework"]
    for r in range(2, wsf.max_row + 1):
        sec = wsf.cell(row=r, column=1).value
        if sec and sec in fw:
            c = wsf.cell(row=r, column=2); c.value = fw[sec]
            c.alignment = Alignment(wrap_text=True, vertical="top")
    wsf.column_dimensions["B"].width = 120
    wb.save(str(path))

def run():
    global _IDS
    df = load_data(use_cache=True); _IDS = df["id"].values
    spend = val(df, "f5") + sum(val(df, c) for c in CATS)
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    nocoll = 1 - df["f3"].fillna(0)
    def rev(k, M): return M * f1 * np.clip(1 - k * f11, 0, 1) * nocoll
    rev_opt = rev(4.0, 16)
    base = spend + rev_opt
    bt = topmask(base)
    cut = base.sort_values(ascending=False).iloc[TOPN - 1]

    # bounded rewards / lend contributions, scaled so max add ~ W (fraction of cut)
    rewards = norm_p95(val(df, "f4")) + norm_p95(val(df, "f21"))   # 0..~6
    lend = norm_p95(val(df, "f17"))                                 # 0..~3
    log = []

    # S1: rewards tilt -- pick W to move a few thousand
    W1 = 0.06 * cut
    s1 = base + W1 * rewards / 6.0
    log.append(f"S1 rewards tilt W={W1:.0f} swaps={int((bt & ~topmask(s1)).sum())}")
    fw1 = {
        "Variables Used": "Spend f5-f10, revolve f1, risk f11, collections f3, plus rewards features f4 (points balance) and f21 (points redeemed) as a light engagement tilt.",
        "Profitability Equation": "Profitability = (f5+..+f10) + 16*f1*clip(1-4*f11,0,1)*(1-f3) + w*[norm(f4)+norm(f21)], w small.",
        "Prediction Logic": "Keeps the calibrated interchange + risk-adjusted net-interest core, then applies a small bounded bonus for rewards engagement (points held and redeemed), which carries customer-value signal partly independent of spend, to resolve borderline top-20% customers.",
        "Variable Selection Logic": "Rewards features are the only non-core features with solo predictive signal (~0.36) that is not fully explained by spend, so they are the best candidate for a complementary boundary refinement; they are added at a deliberately small, capped weight to avoid the distortion seen when they dominate.",
        "Coefficient/Weight Derivation": "Core coefficients unchanged (M=16, k=4). Rewards term normalized to its 95th percentile and scaled to a small fraction (~6%) of the top-20% cut score, so it only reorders near-boundary customers.",
        "Feature Transformations": "Raw dollars for core; rewards features normalized by p95 and clipped; missing->0; f11 clipped [0,1] mean-imputed.",
        "Business Logic": "Engaged rewards customers (holding and actively redeeming points) tend to be durable, high-value relationships; a light tilt recognises this without overriding the primary interchange + net-interest economics.",
        "Assumptions": "1. Core revenue economics dominate. 2. Rewards engagement adds marginal customer-value signal at the boundary. 3. Collections accounts yield no net interest.",
        "Validation Approach": "Directional probe: sized in-data to move a few thousand boundary customers; adopted only if public overlap beats 0.919 by more than the noise band, else discarded.",
    }
    write_submission(s1, OUT / "S1_rewards_tilt.xlsx", fw1)

    # S2: lend capacity tilt
    W2 = 0.06 * cut
    s2 = base + W2 * lend / 3.0
    log.append(f"S2 lend tilt   W={W2:.0f} swaps={int((bt & ~topmask(s2)).sum())}")
    fw2 = {
        "Variables Used": "Spend f5-f10, revolve f1, risk f11, collections f3, plus f17 (total lend line) as a capacity tilt.",
        "Profitability Equation": "Profitability = (f5+..+f10) + 16*f1*clip(1-4*f11,0,1)*(1-f3) + w*norm(f17), w small.",
        "Prediction Logic": "Calibrated core plus a small bounded bonus for available lend line, a proxy for future interest-earning capacity, used only to resolve borderline customers.",
        "Variable Selection Logic": "Lend line has modest solo signal (~0.28) partly independent of current spend; as a forward-looking capacity measure it is a distinct (relationship-depth) family from rewards, giving orthogonal boundary information.",
        "Coefficient/Weight Derivation": "Core unchanged (M=16, k=4); lend term normalized to p95 and scaled to ~6% of the cut score so it only reorders near-boundary customers.",
        "Feature Transformations": "Raw dollars core; f17 normalized by p95 and clipped; missing->0; f11 clipped [0,1] mean-imputed.",
        "Business Logic": "A larger lend line represents underwriting-approved capacity for future interest-bearing balances; among otherwise-equal customers, more capacity signals higher forward profitability.",
        "Assumptions": "1. Core economics dominate. 2. Lend capacity adds marginal forward-looking signal. 3. Collections accounts yield no net interest.",
        "Validation Approach": "Directional probe sized to move a few thousand boundary customers; adopted only on a gain beyond the noise band.",
    }
    write_submission(s2, OUT / "S2_lend_tilt.xlsx", fw2)

    # S3: diversity consensus (robust hedge)
    variants = [base, spend + rev(3.5, 14), spend + rev(3.0, 14), spend + rev(5.0, 14),
                s1, s2]
    rank_sum = sum(pd.Series(v, index=df.index).rank(ascending=True) for v in variants)
    s3 = rank_sum / len(variants)
    log.append(f"S3 consensus   swaps={int((bt & ~topmask(s3)).sum())}")
    fw3 = {
        "Variables Used": "Spend f5-f10, revolve f1, risk f11, collections f3 (core), with rewards f4/f21 and lend f17 entering only through averaged boundary tilts.",
        "Profitability Equation": "Profitability = mean rank over {0.919 model, tied (k,M) variants, rewards-tilt, lend-tilt} of each customer.",
        "Prediction Logic": "Robust hedge: several economically-equivalent calibrated models and two light boundary tilts each rank all customers; their ranks are averaged and the top 20% of the consensus is selected, resolving borderline customers by agreement.",
        "Variable Selection Logic": "Same core drivers; the ensemble averages away the noise in any single parameterisation or tilt, prioritising stability on the hidden 30% split over squeezing the public split.",
        "Coefficient/Weight Derivation": "Component models are the near-tied public optima plus two small, bounded tilts; equal-weight rank averaging (no further tuning).",
        "Feature Transformations": "Per component as described; final combination by average rank.",
        "Business Logic": "Identical interchange + risk-adjusted net-interest economics; ensembling hardens the ranking for reliable generalisation.",
        "Assumptions": "1. Raw-dollar gross-revenue target. 2. Averaging equivalent optima improves private-split robustness. 3. Collections accounts yield no net interest.",
        "Validation Approach": "Chosen for robustness rather than public maximisation; shares the vast majority of its top-20% with the calibrated model while resolving contested-boundary customers by consensus.",
    }
    write_submission(s3, OUT / "S3_diversity_consensus.xlsx", fw3)

    Path("outputs/optimized/_sbuild.txt").write_text("\n".join(log) + "\n")

if __name__ == "__main__":
    run()
