"""
Candidate 10 — ROBUST CONSENSUS (rank-average of all linear candidates)
=======================================================================
The maximally robust submission, intended to be RESERVED for the final
private-leaderboard pick. It rank-averages every distinct linear dollar formula
in this folder (candidates 01-08), so no single coefficient assumption can
dominate. Whatever the public leaderboard says, this consensus is the safest bet
for generalisation to the hidden 30% private split.

Run:  python try2/run_10_ensemble_robust.py
"""
from lib_submit import (load_data, dollar_score, rank_average, write_submission,
                        build_framework, SPEND_ALL, SPEND_CAT)

CANDIDATES = {
    "01_champion":      {**{c: 1.0 for c in SPEND_ALL}, "f1": 3.0, "f17": 0.5},
    "02_econ_interest": {**{c: 1.0 for c in SPEND_ALL}, "f1": 10.0, "f17": 0.5},
    "03_revolve_mid":   {**{c: 1.0 for c in SPEND_ALL}, "f1": 6.0, "f17": 1.0},
    "04_rewards":       {**{c: 1.0 for c in SPEND_ALL}, "f1": 3.0, "f17": 0.5,
                         "f4": 0.015, "f21": 0.015},
    "05_full_ledger":   {**{c: 1.0 for c in SPEND_ALL}, "f1": 8.0, "f17": 1.0,
                         "f4": 0.015, "f21": 0.015},
    "06_category":      {"f5": 0.5, **{c: 1.0 for c in SPEND_CAT}, "f1": 8.0, "f17": 0.5},
    "07_net_ic":        {"f5": 1.0, "f6": 0.7, "f7": 1.0, "f8": 1.0, "f9": 0.7,
                         "f10": 1.0, "f1": 8.0, "f17": 0.5},
    "08_aggressive":    {**{c: 1.0 for c in SPEND_CAT}, "f1": 10.0, "f17": 1.0,
                         "f4": 0.015, "f21": 0.015},
}


def main() -> None:
    df = load_data()
    scores = [dollar_score(df, w) for w in CANDIDATES.values()]
    ens = rank_average(*scores)

    fw = build_framework(
        variables_used=(
            "The union of all linear candidates: spend throughput f5-f10, revolving "
            "balance f1, lend line f17, and rewards f4/f21."
        ),
        equation=(
            "score = mean_over_candidates( pctrank(candidate_k) ) for the 8 linear "
            "raw-dollar revenue formulas 01-08."
        ),
        weight_derivation=(
            "A consensus of eight independently-motivated raw-dollar revenue formulas "
            "(varying the revolve multiplier, rewards inclusion, category weighting, "
            "and net-of-rewards interchange). Each is converted to a percentile rank "
            "and averaged, so the final ordering reflects features that are profitable "
            "across all plausible coefficient choices. This is the most robust "
            "submission and is reserved for the final private-leaderboard pick."
        ),
    )
    path = write_submission(ens, "10_ensemble_robust", fw)
    print(f"  wrote {path.name}  (rank-averaged consensus of candidates 01-08)")


if __name__ == "__main__":
    main()
