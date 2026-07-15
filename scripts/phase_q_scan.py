"""
Phase Q — scan of FRESH, non-falsified levers toward 0.93 (no submission spent)
================================================================================
Each lever is (a) economically grounded, (b) NOT in a leaderboard-falsified
direction, (c) sized by churn vs the 0.919 baseline. A candidate needs to move
>~2000 top-100K members to have any chance of +0.011 (0.93).

Fresh levers considered here:
  Q1  global f5 upscale        : f5 is ORTHOGONAL to catsum (Spearman 0.013) ->
                                 it may carry independent spend/interchange signal
                                 that its 1x weight drowns. spend = a*f5 + catsum.
  Q2  charge-off on spend      : net interchange after credit loss. For risky
                                 customers a fraction of purchases charge off:
                                 spend * clip(1 - c*f11). Never risk-adjusted spend.
  Q3  missing-cat imputation   : impute catsum ~ r*f5 for the missing-cat block
                                 (they DID spend f5 but categories unrecorded).
  Q4  fee/relationship revenue : annual-fee-like revenue per card & supp account
                                 added only where it is real $ (f19,f20) small.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import warnings, numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
from src.load import load_data

CATS = ["f6", "f7", "f8", "f9", "f10"]
TOPN = 100_000
val = lambda df, f: df[f].clip(lower=0).fillna(0.0)
topmask = lambda s: s.rank(ascending=False, method="first") <= TOPN

df = load_data(use_cache=True)
catsum = sum(val(df, c) for c in CATS)
f5 = val(df, "f5")
spend = f5 + catsum
f1 = val(df, "f1")
f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
nocoll = 1 - df["f3"].fillna(0)
gi = 16.0 * f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * nocoll
base = spend + gi
bt = topmask(base)
miss_cat = df["f6"].isna()

# sanity: orthogonality of f5 vs catsum among has-category customers
hc = ~miss_cat
rho = spearmanr(f5[hc], catsum[hc]).correlation
print(f"Spearman(f5, catsum) on has-cat = {rho:.4f}  (near 0 => orthogonal signal)\n")

print(f"{'candidate':34s} {'swaps':>7s}")
print("-" * 46)

# Q1 global f5 upscale
for a in [4, 8, 12, 20]:
    s = a * f5 + catsum + gi
    print(f"Q1_f5x{a:<3d}(global){'':13s} {int((bt & ~topmask(s)).sum()):>7d}")

# Q2 charge-off on spend (risk-adjust interchange)
for c in [0.5, 1.0, 2.0]:
    s = spend * np.clip(1.0 - c * f11, 0.0, 1.0) + gi
    print(f"Q2_chargeoff_c={c:<4.1f}{'':13s} {int((bt & ~topmask(s)).sum()):>7d}")

# Q3 missing-cat imputation catsum ~ r*f5
for r in [4, 8]:
    imp = np.where(miss_cat, r * f5, catsum)
    s = f5 + imp + gi
    print(f"Q3_misscat_impute_r={r:<3d}{'':9s} {int((bt & ~topmask(s)).sum()):>7d}")

# Q4 small relationship/fee revenue (per active/supp card) - value-space
for w in [2000, 5000]:
    s = base + w * (df["f19"].fillna(1) - 1) + w * (df["f20"].fillna(1) - 1)
    print(f"Q4_cardfee_w={w:<6d}{'':11s} {int((bt & ~topmask(s)).sum()):>7d}")
