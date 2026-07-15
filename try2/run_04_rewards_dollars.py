"""
Candidate 04 — CHAMPION + REWARDS IN DOLLARS (isolated lever)
=============================================================
The rewards features (f4 balance, f21 redeemed) probed positive (0.36 each) but
have never been added to the dollar champion. Converting points to dollars at
~1.5 cents/point puts them on the same scale as a spend category (f4 max ~700k
points -> ~$10.5k), so they can contribute real magnitude without dominating.

    score = champion + 0.015*(f4 + f21)
          = (f5+f6+f7+f8+f9+f10) + 3*f1 + 0.5*f17 + 0.015*f4 + 0.015*f21

This isolates ONLY the rewards-dollar lever versus candidate 01, so any score
delta is attributable to rewards.

Run:  python try2/run_04_rewards_dollars.py
"""
from lib_submit import load_data, emit, build_framework, SPEND_ALL

WEIGHTS = {**{c: 1.0 for c in SPEND_ALL}, "f1": 3.0, "f17": 0.5,
           "f4": 0.015, "f21": 0.015}


def main() -> None:
    df = load_data()
    fw = build_framework(
        variables_used=(
            "Champion revenue features (f5-f10, f1, f17) plus f4 Rewards Points "
            "Balance and f21 Rewards Points Redeemed, both converted to dollars."
        ),
        equation="score = (f5+f6+f7+f8+f9+f10) + 3*f1 + 0.5*f17 + 0.015*(f4+f21)",
        weight_derivation=(
            "Rewards points are valued at 1.5 cents each (the mid of the stated "
            "1-2 cents/point transfer value), converting point balances and "
            "redemptions into a dollar-scaled proxy for the accumulated rewards "
            "relationship. This places them on the same magnitude as one spend "
            "category so they add signal without swamping spend."
        ),
    )
    emit(df, WEIGHTS, "04_rewards_dollars", fw)


if __name__ == "__main__":
    main()
