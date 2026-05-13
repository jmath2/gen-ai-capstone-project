# Sales trend visualizations.  This module contains reusable Plotly charts for time-based sales analysis, mirroring the visualizations in the Streamlit app.

import pandas as pd
import plotly.express as px

# Line chart showing monthly sales revenue trends.
def monthly_sales_chart(df: pd.DataFrame):
    
    monthly = (
        df.groupby("Year_Month")["Sales"]
        .sum()
        .reset_index()
        .sort_values("Year_Month")
    )
    monthly["Date"] = pd.to_datetime(monthly["Year_Month"])

    fig = px.line(
        monthly,
        x="Date",
        y="Sales",
        title="Monthly Sales Revenue Trend",
        markers=True,
        template="plotly_white",
    )
    fig.update_traces(line_color="steelblue")
    return fig
