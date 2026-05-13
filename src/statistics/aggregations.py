# Statistical aggregations.  This module computes all core business metrics used throughout the RAG system:
# - product-level stats
# - region-level stats
# - age and gender segmentation
# - time-based summaries (yearly, quarterly, monthly)
# - key insights (top/bottom performers)

from typing import Dict, Tuple
import pandas as pd

# Compute all major aggregations used for analytics and document generation from Preprocessed sales DataFrame with time features and age groups.
def compute_core_aggregations(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:

    total_sales = df["Sales"].sum()

    product_stats = df.groupby("Product").agg(
        Total_Sales=("Sales", "sum"),
        Avg_Sales=("Sales", "mean"),
        Median_Sales=("Sales", "median"),
        Transactions=("Sales", "count"),
        Avg_Satisfaction=("Customer_Satisfaction", "mean"),
    ).round(2)
    product_stats["Revenue_Share"] = (
        product_stats["Total_Sales"] / total_sales * 100
    ).round(2)

    region_stats = df.groupby("Region").agg(
        Total_Sales=("Sales", "sum"),
        Avg_Sales=("Sales", "mean"),
        Median_Sales=("Sales", "median"),
        Transactions=("Sales", "count"),
        Avg_Satisfaction=("Customer_Satisfaction", "mean"),
    ).round(2)
    region_stats["Revenue_Share"] = (
        region_stats["Total_Sales"] / total_sales * 100
    ).round(2)

    age_stats = df.groupby("Age_Group", observed=True).agg(
        Total_Sales=("Sales", "sum"),
        Avg_Sales=("Sales", "mean"),
        Transactions=("Sales", "count"),
        Avg_Satisfaction=("Customer_Satisfaction", "mean"),
    ).round(2)
    age_stats["Revenue_Share"] = (
        age_stats["Total_Sales"] / total_sales * 100
    ).round(2)

    gender_stats = df.groupby("Customer_Gender").agg(
        Total_Sales=("Sales", "sum"),
        Avg_Sales=("Sales", "mean"),
        Transactions=("Sales", "count"),
    ).round(2)
    gender_stats["Revenue_Share"] = (
        gender_stats["Total_Sales"] / total_sales * 100
    ).round(2)

    yearly_stats = df.groupby("Year").agg(
        Total_Sales=("Sales", "sum"),
        Transactions=("Sales", "count"),
        Avg_Satisfaction=("Customer_Satisfaction", "mean"),
    ).round(2)

    quarterly_stats = (
        df.groupby(["Year", "Quarter"])
        .agg(Total_Sales=("Sales", "sum"), Transactions=("Sales", "count"))
        .round(2)
        .reset_index()
    )

    monthly_stats = (
        df.groupby("Year_Month")
        .agg(Total_Sales=("Sales", "sum"), Transactions=("Sales", "count"))
        .round(2)
        .reset_index()
        .sort_values("Year_Month")
    )

    return {
        "product_stats": product_stats,
        "region_stats": region_stats,
        "age_stats": age_stats,
        "gender_stats": gender_stats,
        "yearly_stats": yearly_stats,
        "quarterly_stats": quarterly_stats,
        "monthly_stats": monthly_stats,
    }

# Compute top/bottom performers and summary insights.
def compute_key_insights(stats: Dict[str, pd.DataFrame], df: pd.DataFrame) -> Dict[str, str]:
   
    product_stats = stats["product_stats"]
    region_stats = stats["region_stats"]
    monthly_stats = stats["monthly_stats"]

    best_product = product_stats["Total_Sales"].idxmax()
    worst_product = product_stats["Total_Sales"].idxmin()

    best_region = region_stats["Total_Sales"].idxmax()
    worst_region = region_stats["Total_Sales"].idxmin()

    best_month = monthly_stats.loc[monthly_stats["Total_Sales"].idxmax(), "Year_Month"]
    worst_month = monthly_stats.loc[monthly_stats["Total_Sales"].idxmin(), "Year_Month"]

    avg_satisfaction = df["Customer_Satisfaction"].mean()
    median_sales = df["Sales"].median()
    avg_sales = df["Sales"].mean()

    return {
        "best_product": best_product,
        "worst_product": worst_product,
        "best_region": best_region,
        "worst_region": worst_region,
        "best_month": best_month,
        "worst_month": worst_month,
        "avg_satisfaction": avg_satisfaction,
        "median_sales": median_sales,
        "avg_sales": avg_sales,
    }
