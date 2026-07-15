"""Feature engineering and transformation utilities."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler


def scale_features(
    df: pd.DataFrame,
    numeric_cols: list | None = None,
    method: str = "standard"
) -> pd.DataFrame:
    """
    Scale numeric features.
    
    Args:
        df: Input DataFrame
        numeric_cols: Columns to scale (default: all numeric)
        method: 'standard' (StandardScaler) or 'robust' (RobustScaler)
        
    Returns:
        DataFrame with scaled features
    """
    df = df.copy()
    
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if method == "standard":
        scaler = StandardScaler()
    elif method == "robust":
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df


def create_aggregates(
    df: pd.DataFrame,
    group_col: str | None = None,
    agg_cols: dict | None = None
) -> pd.DataFrame:
    """
    Create aggregate features by group.
    
    Args:
        df: Input DataFrame
        group_col: Column to group by
        agg_cols: Dictionary of {column: [functions]} for aggregation
        
    Returns:
        DataFrame with aggregated features
    """
    if group_col is None or agg_cols is None:
        return df
    
    agg_df = df.groupby(group_col).agg(agg_cols)
    agg_df.columns = ["_".join(col).strip() for col in agg_df.columns.values]
    return agg_df.reset_index()
