# AI-Based Smart Inventory Management System (Simple Base Version)

Forecasts product demand with machine learning and turns the forecast into
inventory decisions: safety stock, reorder point, EOQ and a recommended order quantity.

## Project structure
| File | Purpose |
|---|---|
| `data_generator.py` | Creates synthetic sales history + inventory master data (CSV) |
| `forecasting.py` | Random Forest demand forecaster (lag, rolling mean, calendar features) |
| `inventory_logic.py` | Safety stock, reorder point, EOQ, stock status |
| `main.py` | Runs the whole pipeline, prints a report, saves CSVs and charts |
| `app.py` | Optional Streamlit dashboard |

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python main.py            # command-line report + outputs/ folder
streamlit run app.py      # interactive dashboard
```

## How it works
1. **Data** - daily units sold per product (`data/sales_history.csv`) and current stock, lead time, costs (`data/inventory.csv`).
2. **Forecast** - a Random Forest is trained per product and forecasts the next N days recursively. Hold-out MAE is reported.
3. **Policy**
   - Safety stock = Z x demand std x sqrt(lead time)
   - Reorder point = lead-time demand + safety stock
   - EOQ = sqrt(2 x annual demand x ordering cost / holding cost)
4. **Status** - CRITICAL (below safety stock), REORDER (below reorder point), OVERSTOCK, OK.

## Using your own data
Replace the two CSVs in `data/` keeping the same columns, then run `python main.py`.

## Ideas for extension
LSTM/Prophet/XGBoost models, multi-supplier ordering, database + REST API, email alerts, ABC analysis.
