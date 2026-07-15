"""
Phase R — unit-economics (true-dollar net-profit) model scan (no submission)
============================================================================
Paradigm shift: build customer profit as a REAL P&L in dollars, so revenue
and cost are on the SAME scale and costs actually affect ranking. Prior work
counted spend at face value (~$50k), making real costs ($50-$264) negligible;
that is likely why 'costs never mattered'. Here interchange is ~2% of spend,
net interest ~18% APR, and rewards/benefit costs are subtracted at real value.

We size churn vs the 0.919 baseline and inspect what moves.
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
f5 = val(df, "f5"); f6 = val(df, "f6"); f7 = val(df, "f7")
f8 = val(df, "f8"); f9 = val(df, "f9"); f10 = val(df, "f10")
catsum = f6 + f7 + f8 + f9 + f10
spend = f5 + catsum
f1 = val(df, "f1")
f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
nocoll = 1 - df["f3"].fillna(0)
f4 = val(df, "f4"); f13 = val(df, "f13"); f14 = val(df, "f14")
f16 = val(df, "f16"); f21 = val(df, "f21")

rev_opt = 16.0 * f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * nocoll
base = spend + rev_opt
bt = topmask(base)

# ---- unit economics building blocks (annual $) ----
IR = 0.02          # interchange rate on spend
APR = 0.18         # net interest margin on revolving balance
PV = 0.012         # $ per reward point
# points earned: 5x travel (airlines f6, lodging f9), 1x everything else
pts_earned = 5.0 * (f6 + f9) + 1.0 * (f7 + f8 + f10 + f5)

interchange = IR * spend
net_interest = APR * f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * nocoll
rewards_cost = PV * pts_earned
benefit_cost = f14 + f16 + 50.0 * f13          # airline+ent credits + lounge @ $50
redeemed_cost = 0.01 * f21                       # realized redemption

print("mean annual $ components (population):")
for nm, x in [("interchange", interchange), ("net_interest", net_interest),
              ("rewards_cost", rewards_cost), ("benefit_cost", benefit_cost),
              ("redeemed_cost", redeemed_cost)]:
    print(f"  {nm:14s} mean={x.mean():10,.1f}  p95={np.percentile(x,95):12,.1f}")

def churn(s):
    return int((bt & ~topmask(pd.Series(s, index=df.index))).sum())

print("\n" + "-"*60)
# R-A: revenue only at real rates (no costs) -> tests the rate RATIO
sA = interchange + net_interest
print(f"RA_revenue_only_realrates          swaps={churn(sA):>7d}")

# R-B: revenue - rewards cost (travel 5x) only
sB = interchange + net_interest - rewards_cost
print(f"RB_minus_rewardscost               swaps={churn(sB):>7d}")

# R-C: full unit economics (all costs)
sC = interchange + net_interest - rewards_cost - benefit_cost - redeemed_cost
print(f"RC_full_unit_economics             swaps={churn(sC):>7d}")

# R-D: full but softer rewards (1.5x avg instead of 5x travel) to gauge sensitivity
pts_soft = 1.5 * spend
sD = interchange + net_interest - PV * pts_soft - benefit_cost
print(f"RD_full_softrewards                swaps={churn(sD):>7d}")

# how many boundary customers are travel-heavy (would be demoted by 5x rewards)?
near = (base >= base.sort_values(ascending=False).iloc[TOPN-1]*0.97) & \
       (base <= base.sort_values(ascending=False).iloc[TOPN-1]*1.03)
travel_share = ((f6+f9) / (catsum + 1e-9))
print(f"\nboundary customers n={int(near.sum())}, "
      f"mean travel-share={travel_share[near].mean():.2f}, "
      f"frac travel-heavy(>0.5)={ (travel_share[near]>0.5).mean():.2f}")
