import os
import warnings
import streamlit as st
import pandas as pd
import plotly.express as px

from dotenv import load_dotenv
load_dotenv()

from src.data.load import load_sales_data
from src.data.features import prepare_sales_dataframe
from src.rag.chain import build_rag_system
from src.utilities.memory import build_langchain_history
from src.statistics.aggregations import compute_core_aggregations, compute_key_insights
from src.evaluation.ground_truth import build_ground_truth_examples
from src.evaluation.evaluator import build_evaluator, evaluate_predictions

warnings.filterwarnings("ignore")

# ───────────────────────────────────────────────────────────────
# Page Config
# ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="InsightForge — Business Intelligence Assisted by AI",
    page_icon="🔥",
    layout="wide",
)

# ───────────────────────────────────────────────────────────────
# Load Data
# ───────────────────────────────────────────────────────────────
df = load_sales_data()
df = prepare_sales_dataframe(df)

# Create age groups for visualization
if "Customer_Age" in df.columns:
    df["Customer_Age_Group"] = pd.cut(
        df["Customer_Age"],
        bins=[0, 25, 35, 50, 65, 120],
        labels=["18–25", "26–35", "36–50", "51–65", "65+"],
        right=False
    )


api_key = os.getenv("OPENAI_API_KEY")

# ───────────────────────────────────────────────────────────────
# Sidebar Navigation
# ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔥 InsightForge")

    page = st.radio(
        "Choose a section",
        [
            "🏢 Business Overview",
            "🔮 AI Assistant",
            "📈 Interactive Charts",
            "🔍 Data Explorer",
            "📊 Model Evaluation",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")

# ───────────────────────────────────────────────────────────────
# Business Overview
# ───────────────────────────────────────────────────────────────
if page == "🏢 Business Overview":

    st.title("📊 Business Overview")

    # ─────────────────────────────────────────────
    # High‑Level Metrics
    # ─────────────────────────────────────────────
    total_revenue = df["Sales"].sum()
    avg_order_value = df["Sales"].mean()
    unique_products = df["Product"].nunique()
    unique_regions = df["Region"].nunique()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Revenue", f"${total_revenue:,.0f}")
    col2.metric("Average Order Value", f"${avg_order_value:,.2f}")
    col3.metric("Current Products", unique_products)
    col4.metric("Current Regions", unique_regions)

    st.markdown("---")

    # ─────────────────────────────────────────────
    # Revenue by Region
    # ─────────────────────────────────────────────
    st.subheader("Revenue by Region")

    region_rev = (
        df.groupby("Region")["Sales"]
        .sum()
        .reset_index()
        .sort_values("Sales", ascending=False)
    )

    fig_region = px.pie(
        region_rev,
        names="Region",
        values="Sales",
        hole=0.4,
        color_discrete_sequence=px.colors.qualitative.Set3,
    )
    st.plotly_chart(fig_region, width='stretch')

    st.markdown("---")

    # ─────────────────────────────────────────────
    # Customer Satisfaction Based on Product
    # ─────────────────────────────────────────────
    st.subheader("Customer Satisfaction Based on Product")

    sat = (
        df.groupby("Product")["Customer_Satisfaction"]
        .mean()
        .reset_index()
        .sort_values("Customer_Satisfaction", ascending=False)
    )

    fig_sat = px.bar(
        sat,
        x="Customer_Satisfaction",
        y="Product",
        orientation="h",
        color="Customer_Satisfaction",
        color_continuous_scale="Blues",
        template="plotly_white",
    )
    st.plotly_chart(fig_sat, width='stretch')

    st.markdown("---")

    # ─────────────────────────────────────────────
    # Revenue Trend by Quarter
    # ─────────────────────────────────────────────
    st.subheader("Revenue Trend by Quarter")

    df["Quarter"] = df["Date"].dt.to_period("Q").astype(str)
    quarterly = df.groupby("Quarter")["Sales"].sum().reset_index()

    fig_quarter = px.line(
        quarterly,
        x="Quarter",
        y="Sales",
        markers=True,
        template="plotly_white",
        color_discrete_sequence=["#2E86C1"],
    )
    st.plotly_chart(fig_quarter, width='stretch')


# ───────────────────────────────────────────────────────────────
# AI Assistant
# ───────────────────────────────────────────────────────────────
elif page == "🔮 AI Assistant":

    st.title("🔮 AI Assistant")
    st.caption("Ask any question to receive insights to your business.")

    if not api_key:
        st.error("OPENAI_API_KEY missing in .env")
        st.stop()

    with st.spinner("Spinning up the AI pipeline..."):
        chain, *_ = build_rag_system(df, api_key)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_q = st.chat_input("Ask InsightForge…")

    if user_q:
        lc_history = build_langchain_history(st.session_state.chat_history)
        response = chain.invoke({"question": user_q, "chat_history": lc_history})

        st.session_state.chat_history.append(("user", user_q))
        st.session_state.chat_history.append(("ai", response))

    for role, msg in st.session_state.chat_history:
        if role == "user":
            st.chat_message("user").write(msg)
        else:
            st.chat_message("assistant").write(msg)

    if st.session_state.chat_history:
        if st.button("Clear Conversation"):
            st.session_state.chat_history = []
            st.rerun()

# ───────────────────────────────────────────────────────────────
# Interactive Charts
# ───────────────────────────────────────────────────────────────
elif page == "📈 Interactive Charts":

    st.title("📈 Interactive Charts")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Sales Trends",
        "Product Performance",
        "Customer Segments",
        "Regional Insights"
    ])

    # ─────────────────────────────────────────────
    # TAB 1 — SALES TRENDS
    # ─────────────────────────────────────────────
    with tab1:
        st.subheader("Monthly Revenue Trend")

        monthly = df.groupby("Year_Month")["Sales"].sum().reset_index()
        monthly["Date"] = pd.to_datetime(monthly["Year_Month"])

        # Calculate MoM change
        monthly["MoM_Change"] = monthly["Sales"].pct_change() * 100

        fig = px.line(
            monthly,
            x="Date",
            y="Sales",
            markers=True,
            template="plotly_white",
            title="Revenue Over Time"
        )
        st.plotly_chart(fig, width='stretch')

        # Insight callouts
        st.markdown("### Key Insights")
        peak_month = monthly.loc[monthly["Sales"].idxmax()]
        st.write(f"• **Peak revenue month:** {peak_month['Year_Month']} (${peak_month['Sales']:,.0f})")
        st.write(f"• **Latest MoM change:** {monthly['MoM_Change'].iloc[-1]:.2f}%")

    # ─────────────────────────────────────────────
    # TAB 2 — PRODUCT PERFORMANCE
    # ─────────────────────────────────────────────
    with tab2:
        st.subheader("Revenue by Product")

        prod = df.groupby("Product")["Sales"].sum().reset_index()
        prod["Share"] = prod["Sales"] / prod["Sales"].sum() * 100
        prod = prod.sort_values("Sales", ascending=False)

        fig = px.bar(
            prod,
            x="Product",
            y="Sales",
            color="Sales",
            template="plotly_white",
            title="Product Revenue Contribution"
        )
        st.plotly_chart(fig, width='stretch')

        st.markdown("### Product Insights")
        st.write(f"• **Top product:** {prod.iloc[0]['Product']} (${prod.iloc[0]['Sales']:,.0f})")
        st.write(f"• **Revenue share:** {prod.iloc[0]['Share']:.1f}% of total sales")
        st.write(f"• **Lowest performer:** {prod.iloc[-1]['Product']} (${prod.iloc[-1]['Sales']:,.0f})")

    # ─────────────────────────────────────────────
    # TAB 3 — CUSTOMER SEGMENTS
    # ─────────────────────────────────────────────
    with tab3:
        st.subheader("Customer Demographics")

        # Gender distribution
        gender = df.groupby("Customer_Gender")["Sales"].sum().reset_index()
        fig_gender = px.pie(
            gender,
            names="Customer_Gender",
            values="Sales",
            hole=0.4,
            title="Revenue by Gender",
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        st.plotly_chart(fig_gender, width='stretch')

        # Age distribution
        age = df.groupby("Customer_Age_Group")["Sales"].sum().reset_index()
        fig_age = px.bar(
            age,
            x="Customer_Age_Group",
            y="Sales",
            template="plotly_white",
            title="Revenue by Age Group"
        )
        st.plotly_chart(fig_age, width='stretch')

    # ─────────────────────────────────────────────
    # TAB 4 — REGIONAL INSIGHTS
    # ─────────────────────────────────────────────
    with tab4:
        st.subheader("Regional Revenue Breakdown")

        region = df.groupby("Region")["Sales"].sum().reset_index()
        region = region.sort_values("Sales", ascending=False)

        fig_region = px.bar(
            region,
            x="Region",
            y="Sales",
            template="plotly_white",
            title="Revenue by Region",
            color="Sales"
        )
        st.plotly_chart(fig_region, width='stretch')

        st.markdown("### Regional Highlights")
        st.write(f"• **Top region:** {region.iloc[0]['Region']} (${region.iloc[0]['Sales']:,.0f})")
        st.write(f"• **Lowest region:** {region.iloc[-1]['Region']} (${region.iloc[-1]['Sales']:,.0f})")

# ───────────────────────────────────────────────────────────────
# Data Explorer
# ───────────────────────────────────────────────────────────────
elif page == "🔍 Data Explorer":

    st.title("🔍 Data Explorer")

    # --- Filter Controls ---
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        selected_products = st.multiselect(
            "Filter by Product",
            options=df["Product"].unique()
        )

    with col2:
        selected_regions = st.multiselect(
            "Filter by Region",
            options=df["Region"].unique()
        )

    with col3:
        selected_genders = st.multiselect(
            "Filter by Gender",
            options=df["Customer_Gender"].unique()
        )

    with col4:
        date_range = st.date_input(
            "Date Range",
            value=(df["Date"].min(), df["Date"].max())
        )

    # --- Additional Numeric Filter ---
    min_sales, max_sales = float(df["Sales"].min()), float(df["Sales"].max())
    sales_min, sales_max = st.slider(
        "Sales Amount Range",
        min_value=min_sales,
        max_value=max_sales,
        value=(min_sales, max_sales)
    )

    # --- Apply Filters ---
    filtered = df.copy()

    if selected_products:
        filtered = filtered[filtered["Product"].isin(selected_products)]

    if selected_regions:
        filtered = filtered[filtered["Region"].isin(selected_regions)]

    if selected_genders:
        filtered = filtered[filtered["Customer_Gender"].isin(selected_genders)]

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        filtered = filtered[
            (filtered["Date"] >= pd.to_datetime(start_date)) &
            (filtered["Date"] <= pd.to_datetime(end_date))
        ]

    filtered = filtered[
        (filtered["Sales"] >= sales_min) &
        (filtered["Sales"] <= sales_max)
    ]

    # --- Summary Metrics ---
    st.subheader("📌 Filtered Data Summary")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Records", f"{len(filtered):,}")
    m2.metric("Total Sales", f"${filtered['Sales'].sum():,.2f}")
    m3.metric("Avg Sale", f"${filtered['Sales'].mean():,.2f}")
    m4.metric("Avg Satisfaction", f"{filtered['Customer_Satisfaction'].mean():.2f}")

    # --- Data Table ---
    st.subheader("📄 Filtered Dataset")
    st.dataframe(filtered, width='stretch')


# ───────────────────────────────────────────────────────────────
# Model Evaluation
# ───────────────────────────────────────────────────────────────
elif page == "📊 Model Evaluation":

    st.title("📊 Model Evaluation")
    st.caption("Evaluate InsightForge using ground‑truth answers and GPT‑4o as a judge.")

    if not api_key:
        st.error("OPENAI_API_KEY missing in .env")
        st.stop()

    with st.spinner("Initializing AI system…"):
        rag_chain, *_ = build_rag_system(df, api_key)

    with st.spinner("Computing ground‑truth answers…"):
        stats = compute_core_aggregations(df)
        insights = compute_key_insights(stats, df)
        ground_truth = build_ground_truth_examples(stats, insights)

    evaluator = build_evaluator()

    if st.button("Run Evaluation"):
        with st.spinner("Evaluating model responses…"):
            results = evaluate_predictions(evaluator, ground_truth, rag_chain)

        eval_df = pd.DataFrame(results)

        st.subheader("Evaluation Results")
        st.dataframe(eval_df, width='stretch')

        with st.expander("Show raw evaluation output"):
            st.write(results)
