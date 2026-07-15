"""
Candidate 09 — CORE ENSEMBLE (rank-average of the 3 anchor formulas)
====================================================================
Averages the percentile ranks of the three most defensible formulas:
  * champion            (01: proven 0.770)
  * full ledger         (05: best-guess economic winner)
  * aggressive economic (08: high-variance upside)

Rank-averaging is scale-free and dampens the idiosyncratic errors of any single
formula. This is a robustness play: it should sit close to the best of its
components while being far less likely to collapse on the private leaderboard.

Run:  python try2/run_09_ensemble_core.py
"""
from lib_submit import (load_data, dollar_score, rank_average, write_submission,
                        build_framework, SPEND_ALL, SPEND_CAT)

CHAMPION = {**{c: 1.0 for c in SPEND_ALL}, "f1": 3.0, "f17": 0.5}
FULL_LEDGER = {**{c: 1.0 for c in SPEND_ALL}, "f1": 8.0, "f17": 1.0,
               "f4": 0.015, "f21": 0.015}
AGGRESSIVE = {**{c: 1.0 for c in SPEND_CAT}, "f1": 10.0, "f17": 1.0,
              "f4": 0.015, "f21": 0.015}


def main() -> None:
    df = load_data()
    s1 = dollar_score(df, CHAMPION)
    s2 = dollar_score(df, FULL_LEDGER)
    s3 = dollar_score(df, AGGRESSIVE)
    ens = rank_average(s1, s2, s3)

    fw = build_framework(
        variables_used=(
            "The union of the anchor formulas: spend throughput f5-f10, revolving "
            "balance f1, lend line f17, and rewards f4/f21."
        ),
        equation=(
            "score = mean( pctrank(champion), pctrank(full_ledger), "
            "pctrank(aggressive_econ) ); each component is a raw-dollar revenue formula."
        ),
        weight_derivation=(
            "Three raw-dollar revenue formulas (validated champion, economic full "
            "ledger, aggressive economic) are each converted to percentile ranks and "
            "averaged. Rank-averaging is scale-free and reduces variance from any one "
            "coefficient choice, trading a little peak public score for materially "
            "better robustness on the hidden private split."
        ),
    )
    path = write_submission(ens, "09_ensemble_core", fw)
    print(f"  wrote {path.name}  (rank-averaged ensemble of 01/05/08)")


if __name__ == "__main__":
    main()
