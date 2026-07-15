"""Model building and evaluation utilities."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import spearmanr


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
):
    """
    Split data into train and test sets.
    
    Args:
        X: Features
        y: Target variable
        test_size: Proportion of test set
        random_state: Random seed
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def evaluate_model(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """
    Evaluate model predictions using ranking-based metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Dictionary with evaluation metrics
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    spearman_corr, spearman_pval = spearmanr(y_true, y_pred)
    
    return {
        "rmse": rmse,
        "r2": r2,
        "spearman_correlation": spearman_corr,
        "spearman_pvalue": spearman_pval
    }
