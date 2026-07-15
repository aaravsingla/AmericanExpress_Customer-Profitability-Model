"""
Phase R2 — supervised GBM re-ranker (offline build + sanity, no submission yet)
===============================================================================
Never attempted in this project. Rationale: the probes proved several features
the 0.919 formula IGNORES carry real signal (f4=.36, f21=.36, f17=.28, f13=.25,
well above the .16-.19 noise floor). A gradient-boosted model trained on the
0.919 top-100K (noisy pseudo-labels), using ALL features + missingness flags +
ratios, can exploit those secondaries and interactions to correct boundary
errors toward the TRUE pattern (label-smoothing / self-training effect).

We train, then INSPECT offline:
  - churn vs the 0.919 model (how much it re-ranks)
  - economic sanity: is the new top-100K still spend/revolve driven? does it
    keep collections accounts out? feature importances?
This tells us whether it is a sane, economically-coherent re-ranking worth a
submission -- BEFORE spending one.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from src.load import load_data
from sklearn.ensemble import HistGradientBoostingClassifier

CATS = ["f6", "f7", "f8", "f9", "f10"]
TOPN = 100_000
val = lambda df, f: df[f].clip(lower=0).fillna(0.0)
topmask = lambda s: s.rank(ascending=False, method="first") <= TOPN
FEATS = [f"f{i}" for i in range(1, 24)]

df = load_data(use_cache=True)
catsum = sum(val(df, c) for c in CATS)
spend = val(df, "f5") + catsum
f1 = val(df, "f1")
f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
nocoll = 1 - df["f3"].fillna(0)
rev_opt = 16.0 * f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * nocoll
base = spend + rev_opt
bt = topmask(base)
y = bt.astype(int).values

# ---- feature matrix: raw features (NaN kept; HGB handles native), + flags + ratios ----
X = df[FEATS].copy()
X["miss_cat"] = df["f6"].isna().astype(int)
X["miss_rewards"] = df["f4"].isna().astype(int)
X["miss_lend"] = df["f17"].isna().astype(int)
X["spend"] = spend
X["catsum"] = catsum
X["revolve_x_norisk"] = rev_opt
X["util"] = (f1 / (val(df, "f17") + 1e-6)).clip(0, 5)
X["benefit_per_spend"] = ((val(df, "f14") + val(df, "f16")) / (spend + 1e-6)).clip(0, 1)

# 5-fold out-of-fold predictions to avoid a model just memorising its own labels
from sklearn.model_selection import StratifiedKFold
oof = np.zeros(len(df))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for tr, va in skf.split(X, y):
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=None,
        max_leaf_nodes=63, l2_regularization=1.0,
        min_samples_leaf=200, random_state=0)
    clf.fit(X.iloc[tr], y[tr])
    oof[va] = clf.predict_proba(X.iloc[va])[:, 1]

score = pd.Series(oof, index=df.index)
nt = topmask(score)

out = []
out.append(f"GBM re-ranker: churn vs 0.919 top-100K = {int((bt & ~nt).sum())}")
out.append(f"agreement with 0.919 top-100K = {(bt & nt).sum()/TOPN*100:.1f}%")
# economic sanity of the NEW top-100K
coll_in_new = int((df['f3'].fillna(0).values[nt.values] > 0).sum())
coll_in_base = int((df['f3'].fillna(0).values[bt.values] > 0).sum())
out.append(f"collections accounts in NEW top = {coll_in_new} (base had {coll_in_base})")
out.append(f"NEW top mean spend = {spend[nt].mean():,.0f} vs base {spend[bt].mean():,.0f}")
out.append(f"NEW top mean revolve = {f1[nt].mean():,.0f} vs base {f1[bt].mean():,.0f}")
# what does the GBM think matters? permutation-free: use a quick full-fit importance proxy
clf_full = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
        max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
clf_full.fit(X, y)
# rough importance via single-pass permutation on a sample
from sklearn.inspection import permutation_importance
samp = X.sample(20000, random_state=1)
ys = y[samp.index]
pi = permutation_importance(clf_full, samp, ys, n_repeats=3, random_state=1, scoring="roc_auc")
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
out.append("\ntop-12 feature importances (permutation, AUC drop):")
for k, v in imp.head(12).items():
    out.append(f"  {k:20s} {v:.4f}")

Path("outputs/optimized/_rerank.txt").write_text("\n".join(out) + "\n")

# save the ranking for potential submission
pd.DataFrame({"id": df["id"].values, "score": oof}).to_parquet(
    "outputs/optimized/_rerank_scores.parquet", index=False)
