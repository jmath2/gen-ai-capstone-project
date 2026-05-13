# High-level summary.  This module converts computed aggregations and insights into structured,
# human-readable summaries. These summaries are used to generate RAG documents
# and can also be displayed directly in dashboards or reports.

from typing import Dict
import pandas as pd

# Create a formatted overall business review.
def build_overall_review(df: pd.DataFrame, insights: Dict[str, str]) -> str:

    total_sales = df["Sales"].sum()
    avg_sales = insights["avg_sales"]
    median_sales = insights["median_sales"]
    avg_sat = insights["avg_satisfaction"]

    return f"""
OVERALL BUSINESS REVIEW:
- Total Sales Revenue     : ${total_sales:,.2f}
- Total Transactions      : {len(df):,}
- Average Sales per Transaction : ${avg_sales:,.2f}
- Median Sales per Transaction  : ${median_sales:,.2f}
- Average Customer Satisfaction    : {avg_sat:.2f} / 5.0
- Date Range              : {df['Date'].min().date()} → {df['Date'].max().date()}
"""

# Create a formatted product performance review.
def build_product_review(product_stats: pd.DataFrame) -> str:
   
    text = "PRODUCT PERFORMANCE REVIEW:\n"
    for prod, row in product_stats.iterrows():
        text += (
            f"\n{prod}:\n"
            f"  Total Sales    : ${row['Total_Sales']:,.2f} ({row['Revenue_Share']}%)\n"
            f"  Average Sales      : ${row['Avg_Sales']:,.2f}\n"
            f"  Median Sales   : ${row['Median_Sales']:,.2f}\n"
            f"  Transactions   : {int(row['Transactions']):,}\n"
            f"  Average Customer Satisfaction: {row['Avg_Satisfaction']:.2f}/5.0\n"
        )
    return text

# Create a formatted regional performance review
def build_region_review(region_stats: pd.DataFrame) -> str:

    text = "REGIONAL SALES REVIEW:\n"
    for region, row in region_stats.iterrows():
        text += (
            f"\n{region} Region:\n"
            f"  Total Sales    : ${row['Total_Sales']:,.2f} ({row['Revenue_Share']}%)\n"
            f"  Average Sales      : ${row['Avg_Sales']:,.2f}\n"
            f"  Average Customer Satisfaction: {row['Avg_Satisfaction']:.2f}/5.0\n"
        )
    return text

# Create a formatted time-based review
def build_temporal_review(yearly_stats, quarterly_stats, monthly_stats) -> str:

    text = "TIME BASED SALES REVIEW:\n\nYearly:\n"
    for yr, row in yearly_stats.iterrows():
        text += (
            f"  {yr}: ${row['Total_Sales']:,.2f} "
            f"({int(row['Transactions'])} transactions, avg sat {row['Avg_Satisfaction']:.2f})\n"
        )

    text += "\nQuarterly:\n"
    for _, row in quarterly_stats.iterrows():
        text += (
            f"  {int(row['Year'])} Q{int(row['Quarter'])}: "
            f"${row['Total_Sales']:,.2f} ({int(row['Transactions'])} transactions)\n"
        )

    text += "\nMonthly:\n"
    for _, row in monthly_stats.iterrows():
        text += (
            f"  {row['Year_Month']}: "
            f"${row['Total_Sales']:,.2f} ({int(row['Transactions'])} transactions)\n"
        )

    return text

# Create a formatted customer demographics review
def build_demographics_review(age_stats, gender_stats) -> str:

    text = "CUSTOMER DEMOGRAPHICS:\n\nBy Age Group:\n"
    for age, row in age_stats.iterrows():
        text += (
            f"  {age}: ${row['Total_Sales']:,.2f} "
            f"({row['Revenue_Share']}%), avg sat {row['Avg_Satisfaction']:.2f}\n"
        )

    text += "\nBy Gender:\n"
    for gender, row in gender_stats.iterrows():
        text += (
            f"  {gender}: ${row['Total_Sales']:,.2f} "
            f"({row['Revenue_Share']}%), avg per tx ${row['Avg_Sales']:,.2f}\n"
        )

    return text
