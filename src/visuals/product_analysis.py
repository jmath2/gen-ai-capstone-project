# Product performance visualizations.  This module provides reusable Plotly charts for analyzing product-level
# sales and customer satisfaction.

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Create a two-panel chart showing:
# - Total sales by product
# - Average satisfaction by product
def product_performance_chart(df: pd.DataFrame):

    prod = (
        df.groupby("Product")
        .agg(
            Total_Sales=("Sales", "sum"),
            Avg_Satisfaction=("Customer_Satisfaction", "mean"),
        )
        .round(2)
        .reset_index()
        .sort_values("Total_Sales", ascending=True)
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Total Sales by Product", "Avg Satisfaction"),
    )

    fig.add_trace(
        go.Bar(
            y=prod["Product"],
            x=prod["Total_Sales"],
            orientation="h",
            marker_color="steelblue",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            y=prod["Product"],
            x=prod["Avg_Satisfaction"],
            orientation="h",
            marker_color="coral",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title="Product Category Analysis",
        template="plotly_white",
        showlegend=False,
    )

    return fig
