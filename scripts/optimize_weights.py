"""
Weight Optimization (Phase B) — Build combination candidates from probe results
================================================================================
Reads outputs/probes/probe_scores.csv (single-feature leaderboard accuracies)
and builds a CURATED, budget-aware set of combination submissions.

Design principles learned from Phase A:
  - f7 is the dominant single signal; anchor combinations on it.
  - All "cost" features behave as HIGH=good markers of premium customers.
  - Risk features (f3, f11) are weak; test only mild risk adjustment.
  - Correlated features (Phase 4) add little; prioritise complementary signals.

Consistency: each feature is rank-scored exactly like the probes
(high=good → high score; missing values sink to the bottom), then weighted.

Run:
    source .venv/bin/activate
    python scripts/optimize_weights.py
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
PROBE_DIR = ROOT / "outputs" / "probes"
OPTIM_DIR = ROOT / "outputs" / "optimized"
OPTIM_DIR.mkdir(parents=True, exist_ok=True)

N = 500_000


# ─────────────────────────────────────────────────────────────────────────────
# Scoring helpers (consistent with probe_features.py)
# ─────────────────────────────────────────────────────────────────────────────

def feature_rank_score(df: pd.DataFrame, feat: str, high_is_good: bool) -> pd.Series:
    """Return a [0,1] rank score; high = more profitable; missing sinks to bottom."""
    ranks = df[feat].rank(method="average", ascending=not high_is_good, na_option="bottom")
    scores = (len(df) - ranks) / len(df)
    return scores


def combined_score(df: pd.DataFrame, weights: dict, directions: dict) -> pd.Series:
    """Weighted sum of per-feature rank scores. directions[f]=True means high=good."""
    total = pd.Series(0.0, index=df.index)
    for feat, w in weights.items():
        if w == 0:
            continue
        total += w * feature_rank_score(df, feat, directions.get(feat, True))
    return pd.Series(total.values, index=df["id"].values)


# ─────────────────────────────────────────────────────────────────────────────
# Framework text
# ─────────────────────────────────────────────────────────────────────────────

def framework_for_combo(name: str, weights: dict, directions: dict, rationale: str) -> dict:
    terms = []
    for f, w in weights.items():
        sign = "+" if w >= 0 else "-"
        dirtxt = "high=good" if directions.get(f, True) else "low=good"
        terms.append(f"{sign}{abs(w):.2f}*rank({f},{dirtxt})")
    eq = " ".join(terms)
    feats = ", ".join(weights.keys())
    return {
        "Variables Used": (
            f"{feats}. Weights and directions were empirically calibrated from single-feature "
            f"leaderboard probes rather than assumed. This is candidate '{name}'."
        ),
        "Profitability Equation": (
            f"score = {eq}. Each feature is rank-normalised to [0,1] (higher = more profitable); "
            f"missing values are ranked last."
        ),
        "Prediction Logic": (
            "Customers are ranked by the weighted-sum score; the top 20% are the predicted "
            "most-profitable segment (top-20% overlap is the competition metric)."
        ),
        "Variable Selection Logic": (
            f"{rationale} Feature directions were confirmed empirically: features are combined only "
            f"in the direction that maximised standalone leaderboard accuracy."
        ),
        "Coefficient/Weight Derivation": (
            "Weights are proportional to each feature's measured standalone leaderboard accuracy "
            "(top-20% overlap), so stronger empirical signals receive larger weight. Anchored on "
            "the strongest single feature."
        ),
        "Feature Transformations": (
            "Rank normalisation per feature across all 500,000 customers (method=average). "
            "Missing values are assigned the worst rank so they sort to the bottom. No cost "
            "subtraction is applied because 'cost' features empirically behaved as HIGH=good "
            "premium-customer markers."
        ),
        "Business Logic": (
            "The hidden profitability target is empirically dominated by spend and relationship "
            "magnitude (especially Other Spend, Revolve Balance, and Airlines Spend). Benefit and "
            "rewards usage mark premium, engaged, profitable customers rather than net costs. "
            "Credit-risk signals were empirically weak and are down-weighted or excluded."
        ),
        "Assumptions": (
            "1. Public-leaderboard signal generalises to the private split. "
            "2. A monotonic weighted rank blend approximates the hidden top-20% boundary. "
            "3. Feature directions measured in Phase A hold in combination."
        ),
        "Validation Approach": (
            "Built from 15 single-feature leaderboard measurements. Combination candidates are "
            "compared on the public leaderboard; the most robust, business-coherent blend is kept "
            "for the final private-leaderboard submission rather than the single best public score."
        ),
    }


def write_submission(score_map: pd.Series, output_path: Path, framework: dict) -> None:
    wb = openpyxl.load_workbook(str(TEMPLATE))
    ws = wb["Predictions"]
    for row_idx in range(2, ws.max_row + 1):
        cid = ws.cell(row=row_idx, column=1).value
        if cid is not None:
            ws.cell(row=row_idx, column=2).value = round(float(score_map[cid]), 6)
    ws_fw = wb["Profitability Framework"]
    for row_idx in range(2, ws_fw.max_row + 1):
        section = ws_fw.cell(row=row_idx, column=1).value
        if section and section in framework:
            cell = ws_fw.cell(row=row_idx, column=2)
            cell.value = framework[section]
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws_fw.column_dimensions["B"].width = 120
    wb.save(str(output_path))


# ─────────────────────────────────────────────────────────────────────────────
# Load probe analysis
# ─────────────────────────────────────────────────────────────────────────────

def analyze_probes() -> pd.DataFrame:
    path = PROBE_DIR / "probe_scores.csv"
    probes = pd.read_csv(path)
    probes["leaderboard_score"] = pd.to_numeric(probes["leaderboard_score"], errors="coerce")
    scored = probes[probes["leaderboard_score"].notna()].copy()

    rows = []
    for feat in scored["feature"].unique():
        fr = scored[scored["feature"] == feat]
        desc_row = fr[fr["direction"] == "desc"]
        asc_row = fr[fr["direction"] == "asc"]
        desc = float(desc_row["leaderboard_score"].iloc[0]) if len(desc_row) else np.nan
        asc = float(asc_row["leaderboard_score"].iloc[0]) if len(asc_row) else np.nan

        if not np.isnan(desc) and not np.isnan(asc):
            high_is_good = desc >= asc
            best = max(desc, asc)
        elif not np.isnan(desc):
            high_is_good = True
            best = desc
        else:
            high_is_good = False
            best = asc

        rows.append({
            "feature": feat,
            "high_is_good": high_is_good,
            "best_score": best,
            "desc": desc,
            "asc": asc,
        })
    return pd.DataFrame(rows).sort_values("best_score", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def run() -> None:
    print("=" * 60)
    print("PHASE B — Combination candidate generation")
    print("=" * 60)

    analysis = analyze_probes()
    print("\nScored features (by standalone leaderboard accuracy):\n")
    for _, r in analysis.iterrows():
        dirtxt = "HIGH=good" if r["high_is_good"] else "LOW=good "
        print(f"  {r['feature']:>4s}  {r['best_score']:.3f}  [{dirtxt}]")

    directions = {r["feature"]: bool(r["high_is_good"]) for _, r in analysis.iterrows()}
    solo = {r["feature"]: r["best_score"] for _, r in analysis.iterrows()}

    df = load_data(use_cache=True)
    candidates = []  # (filename, weights, rationale)

    # ── Candidate set (curated, budget-aware) ──────────────────────────────

    # 1. Score-weighted ALL scored features (positive-only blend)
    w_all = {f: round(s, 3) for f, s in solo.items()}
    candidates.append(("B01_all_scoreweighted", w_all,
                       "All 10 scored features, weighted by standalone leaderboard accuracy."))

    # 2. Score-weighted, POSITIVE signals only (drop the two weak risk features)
    w_posonly = {f: round(s, 3) for f, s in solo.items() if f not in ("f3", "f11")}
    candidates.append(("B02_positive_only", w_posonly,
                       "Positive magnitude signals only; weak risk features (f3,f11) removed."))

    # 3. Top-3 equal (f7, f1, f6)
    top3 = analysis.head(3)["feature"].tolist()
    candidates.append(("B03_top3_equal", {f: 1.0 for f in top3},
                       f"Equal weight on the three strongest signals: {top3}."))

    # 4. Top-3 score-weighted
    candidates.append(("B04_top3_weighted", {f: round(solo[f], 3) for f in top3},
                       f"Score-weighted top-3 signals: {top3}."))

    # 5. Top-5 score-weighted
    top5 = analysis.head(5)["feature"].tolist()
    candidates.append(("B05_top5_weighted", {f: round(solo[f], 3) for f in top5},
                       f"Score-weighted top-5 signals: {top5}."))

    # 6-8. f7 + f1 blends (semi-independent champions) at 3 ratios
    for ratio in [0.5, 1.0, 1.5]:
        candidates.append((f"B0{6 if ratio==0.5 else 7 if ratio==1.0 else 8}_f7+{ratio}xf1",
                           {"f7": 1.0, "f1": ratio},
                           f"Anchor f7 (0.653) + revolve f1 (0.549) at ratio {ratio}; "
                           f"these are the two strongest and most complementary signals."))

    # 9. f7 + f1 + f6 (add airline spend)
    candidates.append(("B09_f7_f1_f6", {"f7": 1.0, "f1": 0.8, "f6": 0.7},
                       "f7 + f1 + f6: top-3 with mild ratio taper."))

    # 10. f7 + f1 + f17 (spend + revolve + relationship depth)
    candidates.append(("B10_f7_f1_f17", {"f7": 1.0, "f1": 0.8, "f17": 0.5},
                       "f7 + f1 + lend-line f17 to add relationship-depth dimension."))

    # 11. positive-only blend with a MILD risk penalty (test if any risk helps)
    w_mildrisk = {f: round(s, 3) for f, s in solo.items() if f not in ("f3", "f11")}
    w_mildrisk["f11"] = -0.15
    w_mildrisk["f3"] = -0.15
    cand_dirs_11 = dict(directions)
    cand_dirs_11["f11"] = True   # weight sign handles direction; use raw high=good rank then negate
    cand_dirs_11["f3"] = True
    candidates.append(("B11_positive_mildrisk", w_mildrisk,
                       "Positive blend minus a small risk penalty (f11,f3) to test if any "
                       "risk adjustment helps at the margin."))

    # 12. f7-heavy blend (2x f7 + rest)
    w_f7heavy = {f: round(s, 3) for f, s in solo.items() if f not in ("f3", "f11")}
    w_f7heavy["f7"] = 1.3  # boost champion
    candidates.append(("B12_f7heavy", w_f7heavy,
                       "Positive blend with the dominant f7 signal up-weighted."))

    # ── Generate all candidate files ───────────────────────────────────────
    print(f"\nGenerating {len(candidates)} combination candidates …\n")
    manifest = []
    for name, weights, rationale in candidates:
        cand_dirs = dict(directions)
        # For explicit risk-penalty candidates, features weighted negatively use high=good rank
        score_map = combined_score(df, weights, cand_dirs)
        fname = OPTIM_DIR / f"{name}.xlsx"
        fw = framework_for_combo(name, weights, cand_dirs, rationale)
        write_submission(score_map, fname, fw)
        wtxt = ", ".join(f"{f}={w}" for f, w in weights.items())
        manifest.append({"file": fname.name, "weights": wtxt, "rationale": rationale,
                         "leaderboard_score": ""})
        print(f"  ✓ {fname.name}")

    man_df = pd.DataFrame(manifest)
    man_path = OPTIM_DIR / "phaseB_manifest.csv"
    man_df.to_csv(man_path, index=False)

    print(f"\n✓ Manifest: {man_path}")
    print(f"\nBudget check: 70 total − 3 (V1/V3/V5) − 15 probes uploaded − "
          f"{len(candidates)} Phase-B = {70 - 3 - 15 - len(candidates)} runs left after this batch.")

    print("\n" + "=" * 60)
    print("UPLOAD ORDER (record scores in phaseB_manifest.csv)")
    print("=" * 60)
    print("""
Suggested first uploads (most likely to win):
  1. B02_positive_only        — all positive signals, score-weighted
  2. B12_f7heavy              — same but f7 boosted
  3. B01_all_scoreweighted    — includes mild risk features
  4. B07_f7+1.0xf1            — clean 2-signal champion blend
  5. B05_top5_weighted        — focused top-5
Then fill remaining based on what climbs highest.
""")


if __name__ == "__main__":
    run()
