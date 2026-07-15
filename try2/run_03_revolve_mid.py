"""
Candidate 03 — REVOLVE MID-POINT + STRONGER LEND LINE
=====================================================
Brackets the revolve-multiplier search between the champion (3x) and the
economic estimate (10x). If both 02 and 01 score well, the optimum is likely
near this 6x point. Also bumps lend line to 1.0 to test relationship value.

    score = (f5+f6+f7+f8+f9+f10) + 6*f1 + 1.0*f17

Run:  python try2/run_03_revolve_mid.py
"""
from lib_submit import load_data, emit, build_framework, SPEND_ALL

WEIGHTS = {**{c: 1.0 for c in SPEND_ALL}, "f1": 6.0, "f17": 1.0}


def main() -> None:
    df = load_data()
    fw = build_framework(
        variables_used=(
            "Spend throughput (f5-f10), revolving balance f1, and lend line f17."
        ),
        equation="score = (f5+f6+f7+f8+f9+f10) + 6*f1 + 1.0*f17",
        weight_derivation=(
            "Revolve multiplier of 6 is the midpoint between the validated champion "
            "(3x) and the economics-implied value (10x), used to triangulate the "
            "optimal interest weight from three points. Lend line raised to 1.0 to "
            "test whether relationship depth deserves more weight than the champion's 0.5."
        ),
    )
    emit(df, WEIGHTS, "03_revolve_mid", fw)


if __name__ == "__main__":
    main()
