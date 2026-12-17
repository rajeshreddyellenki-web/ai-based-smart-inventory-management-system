"""Streamlit dashboard.  Run with:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from main import run

st.set_page_config(page_title="Smart Inventory", layout="wide")
st.title("AI-Based Smart Inventory Management System")

horizon = st.sidebar.slider("Forecast horizon (days)", 7, 60, 30)
service = st.sidebar.slider("Service level", 0.80, 0.99, 0.95, 0.01)


@st.cache_data(show_spinner="Training models...")
def get_results(h, s):
    report, forecasts, sales = run(h, s)
    return report, pd.DataFrame(forecasts), sales


report, forecasts, sales = get_results(horizon, service)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Products", len(report))
c2.metric("Critical", int((report.status == "CRITICAL").sum()))
c3.metric("Reorder", int((report.status == "REORDER").sum()))
c4.metric("Overstock", int((report.status == "OVERSTOCK").sum()))

st.subheader("Inventory status & recommendations")
colors = {"CRITICAL": "#f8b4b4", "REORDER": "#fde68a", "OVERSTOCK": "#bfdbfe", "OK": "#bbf7d0"}
st.dataframe(report.style.apply(
    lambda r: [f"background-color: {colors[r.status]}"] * len(r), axis=1),
    use_container_width=True)

st.subheader("Demand forecast")
choice = st.selectbox("Product", report.product_id + " - " + report.product_name)
pid = choice.split(" - ")[0]
hist = (sales[sales.product_id == pid].set_index("date")["units_sold"].tail(60))
chart = pd.concat([hist.rename("Actual"), forecasts[pid].rename("Forecast")], axis=1)
st.line_chart(chart)

st.download_button("Download report (CSV)", report.to_csv(index=False), "inventory_report.csv")
