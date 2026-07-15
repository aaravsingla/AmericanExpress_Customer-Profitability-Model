"""
Candidate 05 — FULL DOLLAR LEDGER (best-guess winning formula)
==============================================================
Combines the two most promising untested levers at once: economic revolve
weighting AND rewards-in-dollars, plus a stronger lend line. This is the single
formula that best expresses "issuer revenue in dollars" and is my top pick to
break past 0.77.

    score = (f5+f6+f7+f8+f9+f10) + 8*f1 + 1.0*f17 + 0.015*(f4 + f21)

Run:  python try2/run_05_full_ledger.py
"""
from lib_submit import load_data, emit, build_framework, SPEND_ALL

WEIGHTS = {**{c: 1.0 for c in SPEND_ALL}, "f1": 8.0, "f17": 1.0,
           "f4": 0.015, "f21": 0.015}


def main() -> None:
    df = load_data()
    fw = build_framework(
        variables_used=(
            "Full revenue ledger: spend throughput f5-f10 (interchange), revolving "
            "balance f1 (interest), lend line f17 (lending value), and rewards f4/f21 "
            "(accumulated rewards relationship), all expressed in dollars."
        ),
        equation="score = (f5+f6+f7+f8+f9+f10) + 8*f1 + 1.0*f17 + 0.015*(f4+f21)",
        weight_derivation=(
            "A single dollar-denominated P&L proxy. Interchange coefficients = 1 "
            "(spend already in dollars). Revolve = 8, reflecting the ~10x "
            "interest-to-interchange yield ratio with a modest haircut for charge-off "
            "risk. Lend line = 1.0 for relationship value. Rewards points valued at "
            "1.5 cents each. Every term is a genuine revenue dollar, making the score "
            "an interpretable estimated-revenue figure."
        ),
    )
    emit(df, WEIGHTS, "05_full_ledger", fw)


if __name__ == "__main__":
    main()
