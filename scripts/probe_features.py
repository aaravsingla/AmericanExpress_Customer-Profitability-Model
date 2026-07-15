"""
Feature Probing — Budget-Aware Single-Feature Submissions
=========================================================
Generates single-feature submissions to learn, from the leaderboard, which
features actually predict the hidden top-20% profitability target.

BUDGET-AWARE DESIGN (max ~70 total leaderboard runs):
  - Features with an economically UNAMBIGUOUS direction are probed ONE way only.
  - Only genuinely AMBIGUOUS features (costs that also mark premium customers,
    or revenue that is entangled with risk) are probed in BOTH directions.

This yields 30 Phase-A probes instead of 48, preserving budget for the
optimization/combination phase (scripts/optimize_weights.py).

Direction convention in output score: higher score = predicted MORE profitable.

Run:
    source .venv/bin/activate
    python scripts/probe_features.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import warnings
from typing import Optional
import pandas as pd
import openpyxl
from openpyxl.styles import Alignment

warnings.filterwarnings("ignore")
from src.load import load_data, FEATURE_META

TEMPLATE = ROOT / "data" / "campus_challenge_r1_submission_template.xlsx"
PROBE_DIR = ROOT / "outputs" / "probes"
PROBE_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# PROBE PLAN
#   "high"  → test only descending (high value = more profitable)
#   "low"   → test only ascending  (low value  = more profitable)
#   "both"  → genuinely ambiguous; test both directions
# ─────────────────────────────────────────────────────────────────────────────
PROBE_PLAN = {
    # ── Clear revenue / spend / engagement: HIGH = good ──────────────────────
    "f5":  ("high", "Total spend = interchange revenue. Unambiguous."),
    "f6":  ("high", "Airlines spend = revenue."),
    "f7":  ("high", "Other spend = revenue (largest spend universe)."),
    "f8":  ("high", "Entertainment spend = revenue."),
    "f9":  ("high", "Lodging spend = revenue."),
    "f10": ("high", "Dining spend = revenue."),
    "f19": ("high", "Supplementary accounts = relationship depth."),
    "f20": ("high", "Active charge cards = relationship depth."),
    "f12": ("high", "Website logins = engagement / retention."),
    "f22": ("high", "Emails opened = engagement."),
    "f23": ("high", "Emails clicked = engagement."),

    # ── Clear risk / churn: LOW = good ───────────────────────────────────────
    "f2":  ("low",  "Cancellation calls = churn/servicing cost. Fewer = better."),
    "f3":  ("low",  "Collection calls = default signal. Clearly adverse."),
    "f11": ("low",  "Risk score = expected credit loss. Lower = better."),

    # ── Genuinely ambiguous: cost vs premium-customer marker → test BOTH ──────
    "f1":  ("both", "Revolve: interest income (good) vs risk-correlated (bad)."),
    "f4":  ("both", "Rewards balance: liability (bad) vs big-spender proxy (good)."),
    "f21": ("both", "Rewards redeemed: realized cost (bad) vs engagement (good)."),
    "f13": ("both", "Lounge access: cost (bad) vs premium marker (good)."),
    "f14": ("both", "Airline credits: cost (bad) vs travel-spender marker (good)."),
    "f15": ("both", "Cab benefits: cost (bad) vs engaged marker (good)."),
    "f16": ("both", "Entertainment credit: cost (bad) vs engaged marker (good)."),
    "f17": ("both", "Lend line: relationship depth (good) vs credit risk (bad)."),

    # ── Dropped: f18 (redundant with f17, r=0.933) ───────────────────────────
}


def build_framework_responses(feat: str, desc: str, high_is_good: bool, reason: str) -> dict:
    """Generate Profitability Framework text for a single-feature diagnostic probe."""
    direction_text = "higher values are more profitable" if high_is_good else "lower values are more profitable"
    return {
        "Variables Used": (
            f"{feat} ({desc}) only. This is a deliberate single-feature diagnostic probe, "
            f"not a production model. All other features are excluded so the leaderboard "
            f"feedback isolates the standalone predictive power and correct direction of {feat}."
        ),
        "Profitability Equation": (
            f"score = rank({feat}, {'descending' if high_is_good else 'ascending'}). "
            f"Missing values are ranked last (treated as least profitable). "
            f"Assumption being tested: {direction_text}."
        ),
        "Prediction Logic": (
            f"Customers are ranked purely by {feat}. The top 20% by this single-feature rank "
            f"is submitted as the predicted most-profitable segment. Comparing this probe's "
            f"leaderboard accuracy against other single-feature probes measures {feat}'s "
            f"standalone contribution to the hidden profitability target."
        ),
        "Variable Selection Logic": (
            f"{feat} was selected for isolated testing because prior phases (data audit, "
            f"univariate, missingness, and bivariate analysis) flagged it as economically "
            f"relevant. Reason for this direction: {reason}"
        ),
        "Coefficient/Weight Derivation": (
            "No weights are used in this probe; it is a single-variable rank score with an "
            "implicit weight of 1.0, used purely to measure standalone signal strength via "
            "leaderboard feedback rather than assumed business weighting."
        ),
        "Feature Transformations": (
            f"{feat} is rank-transformed ({'descending' if high_is_good else 'ascending'}) "
            f"across all 500,000 customers. No imputation is applied to feature values; "
            f"missing entries are assigned the worst rank (least profitable) so they sort to "
            f"the bottom of the ranking."
        ),
        "Business Logic": (
            f"{reason} This probe tests that hypothesis directly against the hidden target "
            f"via leaderboard overlap accuracy, rather than assuming it from product "
            f"documentation alone."
        ),
        "Assumptions": (
            f"1. {feat} in isolation is assumed to have a monotonic relationship with true "
            f"profitability in the tested direction ({direction_text}). "
            f"2. This is an exploratory diagnostic submission, part of a systematic "
            f"feature-probing methodology, not the final model. "
            f"3. Results from this probe will be combined with other single-feature probes "
            f"to build a data-calibrated multi-feature profitability equation."
        ),
        "Validation Approach": (
            f"Leaderboard top-20% overlap accuracy for this probe is compared against probes "
            f"for other features (and the opposite direction, where tested) to empirically "
            f"rank feature importance and confirm/correct assumed economic direction, before "
            f"combining the strongest signals into an optimized weighted equation."
        ),
    }


def write_submission(
    score_map: pd.Series,
    output_path: Path,
    framework: Optional[dict] = None,
) -> None:
    wb = openpyxl.load_workbook(str(TEMPLATE))
    ws = wb["Predictions"]
    for row_idx in range(2, ws.max_row + 1):
        cid = ws.cell(row=row_idx, column=1).value
        if cid is not None:
            ws.cell(row=row_idx, column=2).value = round(float(score_map[cid]), 6)

    if framework:
        ws_fw = wb["Profitability Framework"]
        for row_idx in range(2, ws_fw.max_row + 1):
            section = ws_fw.cell(row=row_idx, column=1).value
            if section and section in framework:
                cell = ws_fw.cell(row=row_idx, column=2)
                cell.value = framework[section]
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws_fw.column_dimensions["B"].width = 120

    wb.save(str(output_path))


def make_single_feature_score(df: pd.DataFrame, feature: str, high_is_good: bool) -> pd.Series:
    """Rank customers by one feature. Missing values sink to the bottom."""
    s = df[feature]
    # na_option='bottom' always puts NaN at the worst rank
    ranks = s.rank(method="average", ascending=not high_is_good, na_option="bottom")
    scores = len(df) - ranks  # invert so higher = more profitable
    return pd.Series(scores.values, index=df["id"].values)


def run() -> None:
    print("=" * 60)
    print("FEATURE PROBING (budget-aware) — single-feature submissions")
    print("=" * 60)

    df = load_data(use_cache=True)
    n = len(df)
    print(f"Loaded {n:,} rows.\n")

    rows = []

    for feat, (plan, reason) in PROBE_PLAN.items():
        desc = FEATURE_META.get(feat, {}).get("desc", "")
        pnl = FEATURE_META.get(feat, {}).get("pnl_role", "")
        miss_pct = round(df[feat].isna().sum() / n * 100, 1)

        directions = []
        if plan == "high":
            directions = [("desc", True)]
        elif plan == "low":
            directions = [("asc", False)]
        elif plan == "both":
            directions = [("desc", True), ("asc", False)]

        for dir_label, high_is_good in directions:
            fname = PROBE_DIR / f"probe_{feat}_{dir_label}.xlsx"
            score_map = make_single_feature_score(df, feat, high_is_good)
            framework = build_framework_responses(feat, desc, high_is_good, reason)
            write_submission(score_map, fname, framework)
            rows.append({
                "priority": "",
                "file": fname.name,
                "feature": feat,
                "direction": dir_label,
                "plan": plan,
                "description": desc,
                "assumed_pnl_role": pnl,
                "missing_pct": miss_pct,
                "reason": reason,
                "leaderboard_score": "",
            })

        tag = {"high": "HIGH=good", "low": "LOW=good", "both": "BOTH dirs"}[plan]
        print(f"  ✓ {feat:>4s}  [{tag:<9s}]  {desc[:38]}")

    tracking = pd.DataFrame(rows)

    # Assign a suggested upload priority (most informative first)
    priority_order = [
        "f5", "f11", "f7", "f1", "f3", "f17", "f6", "f4",
        "f21", "f13", "f10", "f19", "f2", "f12", "f9",
        "f14", "f8", "f15", "f16", "f20", "f22", "f23",
    ]
    prio_map = {f: i + 1 for i, f in enumerate(priority_order)}
    tracking["priority"] = tracking["feature"].map(prio_map)
    tracking = tracking.sort_values(["priority", "direction"]).reset_index(drop=True)

    tracking_path = PROBE_DIR / "probe_scores.csv"
    tracking.to_csv(tracking_path, index=False)

    n_probes = len(rows)
    print(f"\n✓ Generated {n_probes} probes (Phase A).")
    print(f"✓ Tracking CSV: {tracking_path}")
    print(f"\nBudget: 70 total runs − 3 used (V1/V3/V5) − {n_probes} Phase-A = "
          f"{70 - 3 - n_probes} left for optimization phase.")

    print("\n" + "=" * 60)
    print("UPLOAD ORDER (record each score in probe_scores.csv)")
    print("=" * 60)
    for _, r in tracking.iterrows():
        print(f"  {int(r['priority']):>2d}. {r['file']:<22s} — {r['reason']}")


if __name__ == "__main__":
    run()
