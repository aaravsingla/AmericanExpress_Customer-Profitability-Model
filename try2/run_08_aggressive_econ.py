"""
Candidate 08 — AGGRESSIVE ECONOMIC (drop f5, max revolve, + rewards)
====================================================================
Pushes every empirically-supported lever to its aggressive end simultaneously:
  * drop total-spend f5 entirely (category spends carry the signal),
  * revolve at the full economics-implied 10x,
  * lend line at 1.0,
  * rewards in dollars.

    score = (f6+f7+f8+f9+f10) + 10*f1 + 1.0*f17 + 0.015*(f4 + f21)

This is the high-variance "swing for 0.90" candidate. It is the natural endpoint
if candidates 02/04/06 all individually improve on the champion.

Run:  python try2/run_08_aggressive_econ.py
"""
from lib_submit import load_data, emit, build_framework, SPEND_CAT

WEIGHTS = {**{c: 1.0 for c in SPEND_CAT}, "f1": 10.0, "f17": 1.0,
           "f4": 0.015, "f21": 0.015}


def main() -> None:
    df = load_data()
    fw = build_framework(
        variables_used=(
            "Category spends f6-f10 (total-spend f5 excluded), revolving balance f1, "
            "lend line f17, and rewards f4/f21 in dollars."
        ),
        equation="score = (f6+f7+f8+f9+f10) + 10*f1 + 1.0*f17 + 0.015*(f4+f21)",
        weight_derivation=(
            "Every lever set to its economics-implied aggressive value: total-spend "
            "f5 dropped because it is nearly independent of, and weaker than, the "
            "category spends; revolve at the full 10x interest-to-interchange ratio; "
            "lend line at 1.0; rewards points valued at 1.5 cents. Represents the "
            "endpoint of the coefficient search if the individual-lever candidates "
            "each improve on the champion."
        ),
    )
    emit(df, WEIGHTS, "08_aggressive_econ", fw)


if __name__ == "__main__":
    main()
