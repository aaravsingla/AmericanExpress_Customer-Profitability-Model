"""Data cleaning and preprocessing utilities."""

import pandas as pd
import numpy as np
from typing import Tuple


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "analysis"
) -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    
    Args:
        df: Input DataFrame
        strategy: Strategy for handling missing values
                 - 'analysis': Analyze and report missingness patterns
                 - 'drop': Drop rows with any missing values
                 - 'mean': Fill numeric columns with mean
                 - 'forward_fill': Forward fill (for time series)
    
    Returns:
        DataFrame with missing values handled
    """
    df = df.copy()
    
    if strategy == "analysis":
        # Report missingness patterns
        missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
        if missing_pct.sum() > 0:
            print("Missing values by column:")
            print(missing_pct[missing_pct > 0])
        return df
    
    elif strategy == "drop":
        return df.dropna()
    
    elif strategy == "mean":
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        return df
    
    elif strategy == "forward_fill":
        return df.fillna(method="ffill").fillna(method="bfill")
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def identify_outliers(
    df: pd.DataFrame,
    numeric_cols: list | None = None,
    method: str = "iqr",
    threshold: float = 1.5
) -> pd.DataFrame:
    """
    Identify outliers in numeric columns.
    
    Args:
        df: Input DataFrame
        numeric_cols: Columns to check for outliers (default: all numeric)
        method: 'iqr' (IQR method) or 'zscore'
        threshold: IQR multiplier (1.5) or z-score threshold (3.0)
        
    Returns:
        DataFrame with outlier indicators
    """
    df = df.copy()
    
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    for col in numeric_cols:
        if col not in df.columns:
            continue
        
        if method == "iqr":
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            df[f"{col}_outlier"] = (df[col] < lower_bound) | (df[col] > upper_bound)
        
        elif method == "zscore":
            from scipy import stats
            z_scores = np.abs(stats.zscore(df[col].dropna()))
            df[f"{col}_outlier"] = False
            df.loc[df[col].notna(), f"{col}_outlier"] = z_scores > threshold
    
    return df
