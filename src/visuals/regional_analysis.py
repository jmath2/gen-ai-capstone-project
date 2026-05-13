# Regional performance visualizations.  This module provides reusable Plotly charts for analyzing regional revenue
# and customer satisfaction.


import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Create a two-panel chart showing:
# - Revenue share by region (pie)
# - Average satisfaction by region (bar)
def regional_performance_chart(df: pd.DataFrame):
    
    reg = (
        df.groupby("Region")
        .agg(
            Total_Sales=("Sales", "sum"),
            Avg_Satisfaction=("Customer_Satisfaction", "mean"),
        )
        .round(2)
        .reset_index()
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "pie"}, {"type": "bar"}]],
        subplot_titles=("Revenue Share", "Avg Satisfaction"),
    )

    fig.add_trace(
        go.Pie(
            labels=reg["Region"],
            values=reg["Total_Sales"],
            hole=0.35,
            marker_colors=px.colors.qualitative.Set2,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=reg["Region"],
            y=reg["Avg_Satisfaction"],
            marker_color=px.colors.qualitative.Set2,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title="Regional Analysis",
        template="plotly_white",
        showlegend=False,
    )

    return fig
