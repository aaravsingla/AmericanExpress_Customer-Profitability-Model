"""Compare subtract-floor vs hard-gate forms of the cost-to-serve idea (no submit)."""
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

print(f"{'form':28s} {'C':>7s} {'swaps':>7s} {'gated_out':>10s}")
for C in [10000, 20000, 30000]:
    # subtract-and-clip: shifts whole revolver curve down by C, floors at 0
    sub = spend + np.clip(gi - C, 0, None)
    # hard gate: below-threshold revolvers -> 0 net interest; above -> full
    gate = spend + np.where(gi >= C, gi, 0.0)
    ns = int(((gi > 0) & (gi < C)).sum())
    print(f"{'subtract_clip':28s} {C:>7d} {int((bt & ~topmask(sub)).sum()):>7d} {ns:>10d}")
    print(f"{'hard_gate':28s} {C:>7d} {int((bt & ~topmask(gate)).sum()):>7d} {ns:>10d}")
