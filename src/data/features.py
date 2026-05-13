# This module adds derived time features and demographic groupings to the raw sales DataFrame

from typing import Sequence

import pandas as pd

# Add age ranges
def add_age_groups(
    df: pd.DataFrame,
    bins: Sequence[int] = (17, 25, 35, 45, 55, 70),
    labels: Sequence[str] = ("18-25", "26-35", "36-45", "46-55", "56-69"),
) -> pd.DataFrame:
    df = df.copy()
    df["Age_Group"] = pd.cut(df["Customer_Age"], bins=bins, labels=labels)
    return df

# Add date time features
def add_date_time(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Quarter"] = df["Date"].dt.quarter
    df["Month_Name"] = df["Date"].dt.strftime("%B")
    df["Year_Month"] = df["Date"].dt.to_period("M").astype(str)
    return df

# Set the sales dataframe
def prepare_sales_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = add_date_time(df)
    df = add_age_groups(df)
    return df
