# Customer demographic visualizations.  This module provides reusable Plotly charts for analyzing sales by age group and gender.

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Create a two-panel chart showing: - Sales by age group - Sales by gender
def demographics_chart(df: pd.DataFrame):
    
    age = df.groupby("Age_Group", observed=True)["Sales"].sum().reset_index()
    gender = df.groupby("Customer_Gender")["Sales"].sum().reset_index()

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Sales by Age Group", "Sales by Gender"),
    )

    fig.add_trace(
        go.Bar(
            x=age["Age_Group"].astype(str),
            y=age["Sales"],
            marker_color="mediumseagreen",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=gender["Customer_Gender"],
            y=gender["Sales"],
            marker_color=["mediumpurple", "tomato"],
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title="Customer Demographics",
        template="plotly_white",
        showlegend=False,
    )

    return fig
