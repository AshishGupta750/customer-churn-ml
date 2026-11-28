import re
import pandas as pd


def standardize_column_names(df: pd.DataFrame):
    """
    Convert column names into lowercase snake_case.

    Returns:
        cleaned_df
        column_mapping
    """

    original_columns = df.columns.tolist()

    new_columns = []

    for column in original_columns:

        # Convert to string
        column = str(column)

        # Remove spaces from beginning/end
        column = column.strip()

        # Convert to lowercase
        column = column.lower()

        # Replace spaces/special characters with _
        column = re.sub(r"[^a-z0-9]+", "_", column)

        # Remove _ from beginning/end
        column = column.strip("_")

        new_columns.append(column)

    # Original → New mapping
    mapping = dict(
        zip(original_columns, new_columns)
    )

    # Copy dataframe
    cleaned_df = df.copy()

    # Apply new column names
    cleaned_df.columns = new_columns

    return cleaned_df, mapping


def profile_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a compact data-quality profile.
    """

    profile = pd.DataFrame(index=df.columns)

    profile["dtype"] = df.dtypes.astype(str)

    profile["missing_count"] = df.isna().sum()

    profile["missing_pct"] = (
        df.isna().mean() * 100
    ).round(2)

    profile["unique_count"] = (
        df.nunique(dropna=True)
    )

    profile["min"] = df.min(
        numeric_only=True
    )

    profile["max"] = df.max(
        numeric_only=True
    )

    profile["example_values"] = [
        df[column]
        .dropna()
        .astype(str)
        .head(3)
        .tolist()
        for column in df.columns
    ]

    return profile