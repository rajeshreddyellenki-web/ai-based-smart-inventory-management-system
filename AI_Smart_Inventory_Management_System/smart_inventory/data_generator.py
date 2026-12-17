"""Generate synthetic sales history and inventory master data.

Replace these CSVs with your real data (same columns) to use the system on
actual inventory.
"""
import numpy as np
import pandas as pd

PRODUCTS = [
    # product_id, name, base daily demand, unit_cost, lead_time_days
    ("P001", "Rice 5kg", 40, 180, 5),
    ("P002", "Cooking Oil 1L", 55, 120, 4),
    ("P003", "Sugar 1kg", 60, 45, 3),
    ("P004", "Tea 250g", 30, 95, 6),
    ("P005", "Biscuits Pack", 80, 10, 2),
    ("P006", "Shampoo 200ml", 25, 140, 7),
    ("P007", "Soap Bar", 70, 30, 3),
    ("P008", "Notebook", 20, 35, 8),
]


def generate(days: int = 730, seed: int = 42, out_dir: str = "data"):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days)
    rows = []
    inv_rows = []
    for pid, name, base, cost, lead in PRODUCTS:
        t = np.arange(days)
        trend = 1 + 0.0003 * t
        weekly = 1 + 0.25 * np.isin(dates.dayofweek, [5, 6])  # weekend boost
        yearly = 1 + 0.15 * np.sin(2 * np.pi * dates.dayofyear / 365)
        mean = base * trend * weekly * yearly
        qty = rng.poisson(mean).astype(int)
        for d, q in zip(dates, qty):
            rows.append((d, pid, name, q))
        inv_rows.append({
            "product_id": pid,
            "product_name": name,
            "current_stock": int(base * rng.integers(2, 9)),
            "lead_time_days": lead,
            "unit_cost": cost,
            "ordering_cost": 500,           # cost per purchase order
            "holding_cost_rate": 0.20,      # yearly, fraction of unit cost
        })
    sales = pd.DataFrame(rows, columns=["date", "product_id", "product_name", "units_sold"])
    inventory = pd.DataFrame(inv_rows)
    sales.to_csv(f"{out_dir}/sales_history.csv", index=False)
    inventory.to_csv(f"{out_dir}/inventory.csv", index=False)
    return sales, inventory


if __name__ == "__main__":
    s, i = generate()
    print(f"Generated {len(s)} sales rows and {len(i)} inventory items in ./data")
