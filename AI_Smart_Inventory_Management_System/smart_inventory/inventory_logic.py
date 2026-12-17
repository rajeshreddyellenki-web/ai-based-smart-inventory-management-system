"""Inventory policy: safety stock, reorder point, EOQ and stock status."""
import math
import pandas as pd
from scipy.stats import norm


def compute_policy(item: pd.Series, daily_history: pd.Series,
                   forecast: pd.Series, service_level: float = 0.95) -> dict:
    lead = int(item["lead_time_days"])
    z = norm.ppf(service_level)

    avg_forecast = float(forecast.mean())
    demand_std = float(daily_history.tail(90).std())

    safety_stock = z * demand_std * math.sqrt(lead)
    lead_time_demand = float(forecast.head(lead).sum())
    reorder_point = lead_time_demand + safety_stock

    annual_demand = avg_forecast * 365
    holding = item["unit_cost"] * item["holding_cost_rate"]
    eoq = math.sqrt(2 * annual_demand * item["ordering_cost"] / holding)

    stock = int(item["current_stock"])
    days_cover = stock / avg_forecast if avg_forecast > 0 else float("inf")

    if stock <= safety_stock:
        status = "CRITICAL"
    elif stock <= reorder_point:
        status = "REORDER"
    elif stock > reorder_point + 2 * eoq:
        status = "OVERSTOCK"
    else:
        status = "OK"

    order_qty = 0
    if status in ("CRITICAL", "REORDER"):
        order_qty = max(math.ceil(eoq + reorder_point - stock), 0)

    return {
        "product_id": item["product_id"],
        "product_name": item["product_name"],
        "current_stock": stock,
        "avg_daily_forecast": round(avg_forecast, 1),
        "days_of_cover": round(days_cover, 1),
        "safety_stock": math.ceil(safety_stock),
        "reorder_point": math.ceil(reorder_point),
        "eoq": math.ceil(eoq),
        "status": status,
        "recommended_order_qty": order_qty,
    }
