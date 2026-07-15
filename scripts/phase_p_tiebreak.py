"""
Boundary-restricted relationship-depth tie-break (no submission spent)
======================================================================
Economic idea (CLV refinement, never tested this way):
  Among customers with ~equal single-period profit (spend+interest) sitting
  right at the top-20% boundary, the one with a DEEPER relationship
  (more supplementary accounts f19, more charge cards f20, larger lend line
  f17) is the better long-run bet. Prior global-additive tests of f17/f19/f20
  FAILED because they distort the whole ranking. Restricting the bonus to the
  thin boundary band is the genuinely-new structure: it only re-orders the
  contested customers, leaving the confident interior untouched.

We size churn for several band widths / weights.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from src.load import load_data

CATS = ["f6", "f7", "f8", "f9", "f10"]
TOPN = 100_000
val = lambda df, f: df[f].clip(lower=0).fillna(0.0)
topmask = lambda s: s.rank(ascending=False, method="first") <= TOPN

df = load_data(use_cache=True)
spend = val(df, "f5") + sum(val(df, c) for c in CATS)
f1 = val(df, "f1")
f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
nocoll = 1 - df["f3"].fillna(0)
gi = 16.0 * f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * nocoll
base = spend + gi
bt = topmask(base)
cut = base.sort_values(ascending=False).iloc[TOPN - 1]

# relationship-depth composite (normalized 0..1 each, summed)
def norm01(x):
    x = x.fillna(0.0).clip(lower=0)
    return (x - x.min()) / (x.max() - x.min() + 1e-9)

depth = norm01(val(df, "f17")) + norm01(df["f19"]) + norm01(df["f20"])
depth = depth / 3.0  # 0..1

print(f"cut score = {cut:,.0f}")
print(f"{'band_delta':>10s} {'weight':>8s} {'band_n':>8s} {'swaps':>7s}")
for delta in [0.03, 0.05, 0.08]:
    lo, hi = cut * (1 - delta), cut * (1 + delta)
    inband = (base >= lo) & (base <= hi)
    bw = cut * delta  # half-band width in score units
    for wfrac in [0.5, 1.0, 2.0]:
        w = bw * wfrac  # max bonus as fraction of half-band
        bonus = np.where(inband, w * depth, 0.0)
        s = base + bonus
        print(f"{delta:>10.2f} {wfrac:>8.1f} {int(inband.sum()):>8d} "
              f"{int((bt & ~topmask(s)).sum()):>7d}")
