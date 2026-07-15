"""Data loading and caching utilities."""

from pathlib import Path
import pandas as pd


DATA_DIR = Path(__file__).parent.parent / "data"

FEATURE_META = {
    "id":  {"desc": "Identifier",                           "category": "id",         "pnl_role": None},
    "f1":  {"desc": "Average Revolve Balance last 12m",     "category": "spend",      "pnl_role": "revenue"},
    "f2":  {"desc": "Cancellation Calls last 12m",          "category": "risk",       "pnl_role": "cost"},
    "f3":  {"desc": "Cancellation Calls due to Collection", "category": "risk",       "pnl_role": "cost"},
    "f4":  {"desc": "Rewards Points Balance",               "category": "rewards",    "pnl_role": "cost"},
    "f5":  {"desc": "Total Spend last 12m",                 "category": "spend",      "pnl_role": "revenue"},
    "f6":  {"desc": "Airlines Spend 12m",                   "category": "spend",      "pnl_role": "revenue"},
    "f7":  {"desc": "Other Spend 12m",                      "category": "spend",      "pnl_role": "revenue"},
    "f8":  {"desc": "Entertainment Spend 12m",              "category": "spend",      "pnl_role": "revenue"},
    "f9":  {"desc": "Lodging Spend 12m",                    "category": "spend",      "pnl_role": "revenue"},
    "f10": {"desc": "Dining Spend 12m",                     "category": "spend",      "pnl_role": "revenue"},
    "f11": {"desc": "Average Risk Score 12m",               "category": "risk",       "pnl_role": "cost"},
    "f12": {"desc": "Login Counts to website",              "category": "engagement", "pnl_role": "revenue"},
    "f13": {"desc": "Lounge Access Count",                  "category": "benefits",   "pnl_role": "cost"},
    "f14": {"desc": "Credits used in airlines",             "category": "benefits",   "pnl_role": "cost"},
    "f15": {"desc": "Cab benefits usage",                   "category": "benefits",   "pnl_role": "cost"},
    "f16": {"desc": "Entertainment Credit Used Amount",     "category": "benefits",   "pnl_role": "cost"},
    "f17": {"desc": "Total Lend Line Amount",               "category": "profile",    "pnl_role": "revenue"},
    "f18": {"desc": "Total Consumer Lend Line Amount",      "category": "profile",    "pnl_role": "revenue"},
    "f19": {"desc": "Number of Supplementary Accounts",     "category": "profile",    "pnl_role": "revenue"},
    "f20": {"desc": "Count of Active Charge Cards",         "category": "profile",    "pnl_role": "revenue"},
    "f21": {"desc": "Rewards Points Redeemed 12m",          "category": "rewards",    "pnl_role": "cost"},
    "f22": {"desc": "Emails Opened last 6m",                "category": "engagement", "pnl_role": "revenue"},
    "f23": {"desc": "Emails Clicked last 6m",               "category": "engagement", "pnl_role": "revenue"},
}

FEATURE_COLS = [f for f in FEATURE_META if f != "id"]
CATEGORY_MAP = {f: m["category"] for f, m in FEATURE_META.items()}
PNL_ROLE_MAP = {f: m["pnl_role"] for f, m in FEATURE_META.items()}


def load_data(use_cache: bool = True, refresh_cache: bool = False) -> pd.DataFrame:
    """
    Load AMEX data from CSV or cached parquet.
    Strips BOM from column names and ensures id is a clean integer column.
    """
    parquet_path = DATA_DIR / "campus_challenge_r1_data.parquet"
    csv_path = DATA_DIR / "campus_challenge_r1_data.csv"

    if use_cache and not refresh_cache and parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
        # Strip UTF-8 BOM from column names (id column is affected)
        df.columns = [c.lstrip("\ufeff").lstrip("\xef\xbb\xbf") for c in df.columns]
        if use_cache:
            df.to_parquet(parquet_path, index=False)
    else:
        raise FileNotFoundError(f"Data not found: {csv_path}")

    # Normalise column names regardless of cache source
    df.columns = [c.lstrip("\ufeff") for c in df.columns]

    # Ensure id is integer
    df["id"] = df["id"].astype(int)

    return df


def load_feature_descriptions() -> pd.DataFrame:
    """Load feature descriptions CSV."""
    path = DATA_DIR / "feature_description.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)
