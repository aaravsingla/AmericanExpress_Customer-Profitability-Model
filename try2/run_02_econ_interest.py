"""
Candidate 02 — ECONOMIC INTEREST WEIGHTING (revolve = 10x)
==========================================================
Hypothesis for the 0.77 -> 0.90 gap: revolving balance is under-weighted.

Economics: interchange is ~2% of spend, but interest is ~20% APR on a revolving
balance. Per dollar, revolve income is ~10x interchange income. Since ranking is
scale-invariant, that implies a revolve multiplier near 10, not 3.

    score = (f5+f6+f7+f8+f9+f10) + 10*f1 + 0.5*f17

Run:  python try2/run_02_econ_interest.py
"""
from lib_submit import load_data, emit, build_framework, SPEND_ALL

WEIGHTS = {**{c: 1.0 for c in SPEND_ALL}, "f1": 10.0, "f17": 0.5}


def main() -> None:
    df = load_data()
    fw = build_framework(
        variables_used=(
            "Same revenue features as the champion (f5-f10 spend, f1 revolve, f17 "
            "lend line) but with revolve up-weighted to reflect interest economics."
        ),
        equation="score = (f5+f6+f7+f8+f9+f10) + 10*f1 + 0.5*f17",
        weight_derivation=(
            "Revolve multiplier set to 10 from first-principle issuer economics: "
            "interest yield on a revolving balance (~20% APR) is roughly ten times "
            "the interchange yield on card spend (~2%). Because the metric is "
            "rank-based, only the ratio of interest-to-interchange yield matters, "
            "which fixes the revolve coefficient near 10."
        ),
    )
    emit(df, WEIGHTS, "02_econ_interest", fw)


if __name__ == "__main__":
    main()
