"""
Generate all 10 try2 submissions in one go.
===========================================
Loads the dataset once and writes every candidate .xlsx into try2/submissions/.

Run:
    source .venv/bin/activate
    python try2/run_all.py
"""
import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODULES = [
    "run_01_champion_lock",
    "run_02_econ_interest",
    "run_03_revolve_mid",
    "run_04_rewards_dollars",
    "run_05_full_ledger",
    "run_06_category_focus",
    "run_07_net_interchange",
    "run_08_aggressive_econ",
    "run_09_ensemble_core",
    "run_10_ensemble_robust",
]


def main() -> None:
    print("=" * 64)
    print("try2 — generating all 10 submission candidates")
    print("=" * 64)
    t0 = time.time()
    for name in MODULES:
        print(f"\n[{name}]")
        mod = importlib.import_module(name)
        mod.main()
    dt = time.time() - t0
    print("\n" + "=" * 64)
    print(f"Done. 10 submissions written to try2/submissions/ in {dt:,.0f}s.")
    print("Submit in the order given in try2/STRATEGY.md.")
    print("=" * 64)


if __name__ == "__main__":
    main()
