"""
Candidate 07 — NET-OF-REWARDS INTERCHANGE (travel earns 5x, nets less)
======================================================================
The Premier card pays 5x points on travel (airlines f6, lodging f9) vs 1x
elsewhere. If the hidden target is NET profit, a travel dollar is less
profitable than a non-travel dollar because it costs ~5x more in rewards.

Model net interchange margin per category dollar:
  * non-travel (f5,f7,f8,f10): keep 1.0
  * travel (f6,f9):            0.7  (interchange minus higher 5x rewards cost)
Revolve keeps the economics-implied 8x weight.

    score = f5 + 0.7*f6 + f7 + f8 + 0.7*f9 + f10 + 8*f1 + 0.5*f17

Run:  python try2/run_07_net_interchange.py
"""
from lib_submit import load_data, emit, build_framework

WEIGHTS = {"f5": 1.0, "f6": 0.7, "f7": 1.0, "f8": 1.0, "f9": 0.7, "f10": 1.0,
           "f1": 8.0, "f17": 0.5}


def main() -> None:
    df = load_data()
    fw = build_framework(
        variables_used=(
            "Spend categories f5-f10 with travel categories (f6 airlines, f9 lodging) "
            "discounted for their higher rewards cost, plus revolve f1 and lend f17."
        ),
        equation="score = f5 + 0.7*f6 + f7 + f8 + 0.7*f9 + f10 + 8*f1 + 0.5*f17",
        weight_derivation=(
            "Net interchange margin per dollar differs by category because the "
            "Premier card pays 5x points on travel (airlines, lodging) versus 1x "
            "elsewhere. Travel dollars are therefore discounted to 0.7 to approximate "
            "interchange net of the elevated rewards liability, while non-travel spend "
            "stays at 1.0. Revolve keeps the 8x interest weight."
        ),
    )
    emit(df, WEIGHTS, "07_net_interchange", fw)


if __name__ == "__main__":
    main()
