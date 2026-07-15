"""Is any secondary feature ORTHOGONAL to spend+revolve? (the only way it could add signal)"""
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import warnings, numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
from src.load import load_data

CATS = ["f6", "f7", "f8", "f9", "f10"]
val = lambda df, f: df[f].clip(lower=0).fillna(0.0)
df = load_data(use_cache=True)
spend = val(df, "f5") + sum(val(df, c) for c in CATS)
f1 = val(df, "f1")
f11 = df["f11"].clip(lower=0, upper=1).fillna(df["f11"].mean())
nocoll = 1 - df["f3"].fillna(0)
rev = 16.0 * f1 * np.clip(1.0 - 4.0 * f11, 0.0, 1.0) * nocoll
base = spend + rev

out = ["feature  probe_solo  rho_vs_spend  rho_vs_revolve  rho_vs_base  (on non-missing)"]
probe = {"f4": 0.361, "f21": 0.358, "f17": 0.280, "f13": 0.247, "f14": None,
         "f16": None, "f22": None, "f19": 0.164, "f12": 0.168}
for f, ps in probe.items():
    m = df[f].notna()
    rs = spearmanr(df[f][m], spend[m]).correlation
    rr = spearmanr(df[f][m], rev[m]).correlation
    rb = spearmanr(df[f][m], base[m]).correlation
    out.append(f"{f:6s}  {str(ps):>9s}   {rs:>10.3f}   {rr:>12.3f}   {rb:>9.3f}")
Path("outputs/optimized/_ortho.txt").write_text("\n".join(out) + "\n")
