"""
Candidate 06 — CATEGORY-FOCUSED SPEND (down-weight total-spend f5)
==================================================================
Key finding from try1: f5 (Total Spend) is almost uncorrelated with the sum of
category spends (Spearman ~0.013) and probes WEAKER (0.262) than individual
categories such as f7 (0.653). f5 may be a noisier/different measurement.

This candidate leans on the category spends and revolve, keeping f5 at half
weight rather than dropping it entirely.

    score = 0.5*f5 + (f6+f7+f8+f9+f10) + 8*f1 + 0.5*f17

Run:  python try2/run_06_category_focus.py
"""
from lib_submit import load_data, emit, build_framework, SPEND_CAT

WEIGHTS = {"f5": 0.5, **{c: 1.0 for c in SPEND_CAT}, "f1": 8.0, "f17": 0.5}


def main() -> None:
    df = load_data()
    fw = build_framework(
        variables_used=(
            "Category spends f6-f10 at full weight, total spend f5 at half weight, "
            "revolving balance f1, and lend line f17."
        ),
        equation="score = 0.5*f5 + (f6+f7+f8+f9+f10) + 8*f1 + 0.5*f17",
        weight_derivation=(
            "Category spends receive full weight because they carry the strongest "
            "standalone signal and are nearly independent of total spend f5 "
            "(Spearman ~0.013). f5 is retained at half weight as a partial "
            "cross-check rather than dropped, and revolve keeps the economics-implied "
            "8x interest weight."
        ),
    )
    emit(df, WEIGHTS, "06_category_focus", fw)


if __name__ == "__main__":
    main()
