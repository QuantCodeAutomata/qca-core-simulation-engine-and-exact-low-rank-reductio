"""Data cleaning routines for EBA sovereign holdings data."""

import numpy as np
import pandas as pd


def clean_tiny_negatives(
    df: pd.DataFrame,
    col: str = "holdings_meur",
    threshold: float = -0.001,
) -> pd.DataFrame:
    """Replace values in [threshold, 0) with zero; values below threshold are kept.

    Parameters
    ----------
    df : pd.DataFrame
        Holdings dataframe containing *col*.
    col : str
        Column name to clean.
    threshold : float
        Values >= threshold and < 0 are set to zero.  Values < threshold
        are considered material negatives and left unchanged.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with tiny negatives zeroed.
    """
    df = df.copy()
    mask = (df[col] >= threshold) & (df[col] < 0.0)
    df.loc[mask, col] = 0.0
    return df


def remove_aggregate_placeholders(
    df: pd.DataFrame,
    name_col: str = "institution_name",
) -> pd.DataFrame:
    """Remove rows where the institution name is an aggregate placeholder.

    Aggregate rows (e.g. 'Total', 'Aggregate', 'Average', group totals) are
    identified by a set of known keywords and removed.

    Parameters
    ----------
    df : pd.DataFrame
        Holdings dataframe.
    name_col : str
        Column containing institution names.

    Returns
    -------
    pd.DataFrame
        Filtered copy of *df* with aggregate rows removed.
    """
    aggregate_keywords = [
        "total", "aggregate", "average", "median", "sum",
        "group", "all banks", "sample",
    ]
    pattern = "|".join(aggregate_keywords)
    mask = df[name_col].str.lower().str.contains(pattern, na=False)
    return df[~mask].copy()


def remove_zero_institutions(
    df: pd.DataFrame,
    name_col: str = "institution_name",
    value_col: str = "holdings_meur",
) -> pd.DataFrame:
    """Remove institutions that have no positive disclosed holdings.

    An institution is removed if the maximum value across all its rows is <= 0.

    Parameters
    ----------
    df : pd.DataFrame
        Holdings dataframe.
    name_col : str
        Column containing institution names.
    value_col : str
        Column containing the holdings values.

    Returns
    -------
    pd.DataFrame
        Filtered copy of *df* without zero-only institutions.
    """
    max_per_institution = df.groupby(name_col)[value_col].max()
    valid = max_per_institution[max_per_institution > 0.0].index
    return df[df[name_col].isin(valid)].copy()
