"""
Phase P — Churn analysis for segment-aware candidates (NO submission spent)
===========================================================================
For each candidate model, measure how many of the current 0.919 top-100K it
swaps out (churn). Logic:
  - a model that swaps < ~1,750 members CANNOT clear the +0.005 adoption
    threshold even if every swap is correct -> not worth a submission.
  - a model that swaps a huge number (>15k) is high-variance / likely a
    different (probably worse) target -> risky.
  - the interesting zone is a few thousand swaps concentrated at the boundary.

Candidates (all genuinely untested, economically grounded):
  BASE : spend + 16*f1*clip(1-4*f11)*(1-f3)                    (0.919)
  CTS  : spend + max(0, 16*f1*clip(1-4*f11)*(1-f3) - C)        cost-to-serve floor
  MAXE : max(spend, 16*f1*clip(1-4*f11)*(1-f3))               dominant-engine (OR)
  TSPD : segment spend coef (transactor spend * a)             segment interchange

Run:
    source .venv/bin/activate
    python scripts/phase_p_churn.py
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


def topmask(score):
    return score.rank(ascending=False, method="first") <= TOPN


def churn(base_top, new_top):
    swapped_out = int((base_top & ~new_top).sum())
    return swapped_out  # symmetric since both select exactly TOPN


def main():
    df = load_data(use_cache=True)
    catsum = sum(val(df, c) for c in CATS)
    spend = val(df, "f5") + catsum
    f1 = val(df, "f1")
    f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
    nocoll = 1 - df["f3"].fillna(0)
    gross_int = 16.0 * f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * nocoll

    base = spend + gross_int
    base_top = topmask(base)
    revolver = f1 > 0

    print("Reference: gross interest term distribution (revolvers only)")
    gi_rev = gross_int[revolver & (gross_int > 0)]
    for q in [10, 25, 50, 75, 90]:
        print(f"  p{q:>2} = {np.percentile(gi_rev, q):,.0f}")
    print(f"  mean = {gi_rev.mean():,.0f}\n")

    print(f"{'candidate':32s} {'swaps_vs_base':>14s}  note")
    print("-" * 70)

    # ---- Cost-to-serve floor: net interest = max(0, gross - C) ----
    for C in [2000, 5000, 10000, 20000, 40000]:
        net_int = np.clip(gross_int - C, 0, None)
        s = spend + net_int
        t = topmask(s)
        n_zeroed = int(((gross_int > 0) & (net_int == 0)).sum())
        print(f"CTS_floor_C={C:<7d}{'':13s} {churn(base_top, t):>14d}  "
              f"revolvers zeroed to transactor: {n_zeroed}")

    print()
    # ---- Dominant-engine (OR / max) structure ----
    for w in [1.0]:
        s = np.maximum(spend, gross_int)
        t = topmask(s)
        print(f"MAXE_max(spend,int){'':14s} {churn(base_top, t):>14d}  "
              f"OR structure (max instead of sum)")
    # soft-OR: sum but with a sqrt on the smaller? skip, measure p-norm
    for p in [2, 3]:
        s = (spend ** p + gross_int ** p) ** (1.0 / p)
        t = topmask(s)
        print(f"MAXE_pnorm_p={p:<3d}{'':17s} {churn(base_top, t):>14d}  "
              f"soft-OR (p-norm, ->max as p->inf)")

    print()
    # ---- Segment spend coefficient (transactor interchange re-weight) ----
    for a in [0.9, 1.1, 1.2]:
        coef = np.where(revolver, 1.0, a)
        s = coef * spend + gross_int
        t = topmask(s)
        print(f"TSPD_transactor_x{a:<4.1f}{'':11s} {churn(base_top, t):>14d}  "
              f"transactor spend coef={a}")


if __name__ == "__main__":
    main()
