"""Run the full pipeline: load data -> forecast -> inventory policy -> report."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_generator import generate
from forecasting import DemandForecaster
from inventory_logic import compute_policy

HORIZON = 30
SERVICE_LEVEL = 0.95


def load_data():
    if not (os.path.exists("data/sales_history.csv") and os.path.exists("data/inventory.csv")):
        os.makedirs("data", exist_ok=True)
        generate()
    sales = pd.read_csv("data/sales_history.csv", parse_dates=["date"])
    inventory = pd.read_csv("data/inventory.csv")
    return sales, inventory


def run(horizon=HORIZON, service_level=SERVICE_LEVEL):
    os.makedirs("outputs", exist_ok=True)
    sales, inventory = load_data()
    results, forecasts, accuracy = [], {}, {}

    for _, item in inventory.iterrows():
        s = (sales[sales.product_id == item.product_id]
             .set_index("date")["units_sold"].asfreq("D").fillna(0))
        model = DemandForecaster().fit(s)
        fc = model.predict(horizon)
        forecasts[item.product_id] = fc
        accuracy[item.product_id] = model.mae
        results.append(compute_policy(item, s, fc, service_level))

        # chart
        plt.figure(figsize=(9, 3.5))
        s.tail(60).plot(label="Actual")
        fc.plot(label="Forecast", linestyle="--")
        plt.title(f"{item.product_name} - demand forecast")
        plt.legend(); plt.tight_layout()
        plt.savefig(f"outputs/forecast_{item.product_id}.png", dpi=110)
        plt.close()

    report = pd.DataFrame(results)
    report["forecast_mae"] = report.product_id.map(accuracy).round(2)
    report.to_csv("outputs/inventory_report.csv", index=False)
    pd.DataFrame(forecasts).to_csv("outputs/forecasts.csv")
    return report, forecasts, sales


if __name__ == "__main__":
    report, _, _ = run()
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\n=== AI-Based Smart Inventory Management Report ===\n")
    print(report.to_string(index=False))
    print("\nSaved: outputs/inventory_report.csv, outputs/forecasts.csv, outputs/forecast_*.png")
    urgent = report[report.status.isin(["CRITICAL", "REORDER"])]
    print(f"\nItems needing action: {len(urgent)}")
