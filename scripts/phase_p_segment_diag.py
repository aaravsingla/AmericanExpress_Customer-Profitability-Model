"""
Phase P — Segment diagnostic (NO submission spent)
==================================================
Purpose: validate (not assume) the segment-specific hypothesis before spending
any leaderboard budget. Characterises the composition of the current 0.919
top-100K by economically-meaningful segments and measures how "contested" the
80th-percentile boundary is.

Segments (economic P&L archetypes):
  - transactor  : f1 (revolve) ~ 0  -> profit is interchange-only
  - revolver    : f1 > 0            -> profit = interchange + net interest
  crossed with:
  - has_cat     : category spend f6-f10 present
  - miss_cat    : category spend block missing (23.1%)

Run:
    source .venv/bin/activate
    python scripts/phase_p_segment_diag.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from src.load import load_data

CATS = ["f6", "f7", "f8", "f9", "f10"]
TOPN = 100_000


def val(df, feat):
    return df[feat].clip(lower=0).fillna(0.0)


def best_score(df):
    catsum = sum(val(df, c) for c in CATS)
    spend = val(df, "f5") + catsum
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    nocoll = 1 - df["f3"].fillna(0)
    return spend + 16.0 * f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * nocoll


def main():
    df = load_data(use_cache=True)
    n = len(df)

    # ---- segments ----
    miss_cat = df["f6"].isna()  # category block missing together
    revolver = val(df, "f1") > 0
    in_coll = df["f3"].fillna(0) > 0

    seg = pd.Series("has_transactor", index=df.index)
    seg[(~miss_cat) & revolver] = "has_revolver"
    seg[(miss_cat) & (~revolver)] = "miss_transactor"
    seg[(miss_cat) & (revolver)] = "miss_revolver"

    print(f"Population n={n}\n")
    print("=== Segment sizes (population) ===")
    print(seg.value_counts())
    print(f"\nin_collections: {int(in_coll.sum())} ({in_coll.mean()*100:.1f}%)")
    print(f"miss_category : {int(miss_cat.sum())} ({miss_cat.mean()*100:.1f}%)")
    print(f"revolver (f1>0): {int(revolver.sum())} ({revolver.mean()*100:.1f}%)\n")

    # ---- current top-100K composition ----
    score = best_score(df)
    cut = score.nlargest(TOPN).min()
    top = score >= score.sort_values(ascending=False).iloc[TOPN - 1]
    # robust top-100K mask (handle ties by rank)
    rank = score.rank(ascending=False, method="first")
    top = rank <= TOPN

    print("=== Current 0.919 top-100K composition by segment ===")
    comp = pd.DataFrame({
        "pop": seg.value_counts(),
        "in_top100k": seg[top].value_counts(),
    })
    comp["pop_share_%"] = (comp["pop"] / n * 100).round(1)
    comp["top_share_%"] = (comp["in_top100k"] / TOPN * 100).round(1)
    comp["capture_rate_%"] = (comp["in_top100k"] / comp["pop"] * 100).round(1)
    print(comp.fillna(0))

    print("\n=== miss_category detail in top-100K ===")
    mc_top = int((miss_cat & top).sum())
    print(f"miss_category customers in top-100K: {mc_top} "
          f"({mc_top/TOPN*100:.2f}% of top; they are {miss_cat.mean()*100:.1f}% of pop)")

    # ---- how contested is the boundary? ----
    s_sorted = score.sort_values(ascending=False).values
    cut_val = s_sorted[TOPN - 1]
    band = 0.02  # +/-2% band around the cut in score units
    lo, hi = cut_val * (1 - band), cut_val * (1 + band)
    near = ((score >= lo) & (score <= hi)).sum()
    print(f"\n=== Boundary contest ===")
    print(f"80th-pct cut score = {cut_val:,.0f}")
    print(f"customers within +/-2% of cut: {near} "
          f"(these are the swingable ones)")

    # ---- would a revolve-heavy vs spend-heavy segment carry the boundary? ----
    # decompose score at the boundary: how much comes from spend vs interest
    catsum = sum(val(df, c) for c in CATS)
    spend = val(df, "f5") + catsum
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    nocoll = 1 - df["f3"].fillna(0)
    interest = 16.0 * f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * nocoll

    near_mask = (score >= lo) & (score <= hi)
    print(f"\nAt the boundary band, mean spend term = {spend[near_mask].mean():,.0f}, "
          f"mean interest term = {interest[near_mask].mean():,.0f}")
    print(f"Boundary customers who are interest-dominated (interest>spend): "
          f"{int((interest[near_mask] > spend[near_mask]).sum())} / {int(near_mask.sum())}")

    # fraction of each segment's score that is interest vs spend (top region)
    print("\n=== Score composition within top-100K by segment ===")
    for s in ["has_revolver", "has_transactor", "miss_revolver", "miss_transactor"]:
        m = top & (seg == s)
        if m.sum() == 0:
            continue
        print(f"{s:16s} n={int(m.sum()):6d}  "
              f"spend={spend[m].mean():10,.0f}  interest={interest[m].mean():10,.0f}")


if __name__ == "__main__":
    main()
