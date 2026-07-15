"""
Build final CSV submission files for Round 1
=============================================
Exports competition-ready CSV files from existing XLSX submissions.

Naming convention (team: CreditExpress):
  2026_File1_CreditExpress.csv  -> Predictions (ID, Prediction)
  2026_File2_CreditExpress.csv  -> Profitability Framework (Section, Response)

Output layout:
  final submissions/
    2026_File1_CreditExpress.csv      (V5 — primary submission)
    2026_File2_CreditExpress.csv
    calibration_v1/
      2026_File1_CreditExpress.csv
      2026_File2_CreditExpress.csv
    calibration_v3/
      2026_File1_CreditExpress.csv
      2026_File2_CreditExpress.csv

Run:
    source .venv/bin/activate
    python scripts/build_final_csv_submissions.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from typing import Tuple

import pandas as pd

TEAM_NAME = "CreditExpress"
FINAL_DIR = ROOT / "final submissions"

VARIANTS = {
    "": "outputs/submission_v5.xlsx",           # primary — root of final submissions/
    "calibration_v1": "outputs/submission_v1.xlsx",
    "calibration_v3": "outputs/submission_v3.xlsx",
}


def xlsx_to_csv_pair(xlsx_path: Path, out_dir: Path) -> Tuple[Path, Path]:
    """Export Predictions and Profitability Framework sheets to CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)

    file1 = out_dir / f"2026_File1_{TEAM_NAME}.csv"
    file2 = out_dir / f"2026_File2_{TEAM_NAME}.csv"

    pred = pd.read_excel(xlsx_path, sheet_name="Predictions")
    fw = pd.read_excel(xlsx_path, sheet_name="Profitability Framework")

    # Validate predictions shape
    assert list(pred.columns) == ["ID", "Prediction"], f"Unexpected columns: {pred.columns.tolist()}"
    assert len(pred) == 500_000, f"Expected 500,000 rows, got {len(pred)}"
    assert pred["ID"].is_unique, "Duplicate IDs in predictions"
    assert pred["Prediction"].notna().all(), "Missing predictions found"

    pred.to_csv(file1, index=False)
    fw.to_csv(file2, index=False)

    return file1, file2


def run() -> None:
    print("=" * 60)
    print("Building final CSV submissions")
    print("=" * 60)

    for subfolder, xlsx_rel in VARIANTS.items():
        xlsx_path = ROOT / xlsx_rel
        if not xlsx_path.exists():
            print(f"\n⚠ Skipping {subfolder or 'primary'}: {xlsx_path} not found")
            continue

        out_dir = FINAL_DIR / subfolder if subfolder else FINAL_DIR
        label = subfolder or "primary (V5)"
        print(f"\n[{label}] from {xlsx_rel}")
        file1, file2 = xlsx_to_csv_pair(xlsx_path, out_dir)
        print(f"  ✓ {file1.relative_to(ROOT)}  ({file1.stat().st_size:,} bytes)")
        print(f"  ✓ {file2.relative_to(ROOT)}  ({file2.stat().st_size:,} bytes)")

    print("\n" + "=" * 60)
    print("DONE — upload these two files for your main submission:")
    print(f"  {FINAL_DIR / f'2026_File1_{TEAM_NAME}.csv'}")
    print(f"  {FINAL_DIR / f'2026_File2_{TEAM_NAME}.csv'}")
    print("=" * 60)


if __name__ == "__main__":
    run()
