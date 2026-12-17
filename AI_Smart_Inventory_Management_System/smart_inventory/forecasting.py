"""Demand forecasting with a Random Forest on lag / calendar features."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

LAGS = [1, 7, 14, 28]


def _features(df: pd.DataFrame) -> pd.DataFrame:
    """df has a DatetimeIndex and a 'y' column."""
    out = pd.DataFrame(index=df.index)
    out["dow"] = df.index.dayofweek
    out["month"] = df.index.month
    out["dayofyear"] = df.index.dayofyear
    for lag in LAGS:
        out[f"lag_{lag}"] = df["y"].shift(lag)
    out["roll7"] = df["y"].shift(1).rolling(7).mean()
    out["roll28"] = df["y"].shift(1).rolling(28).mean()
    return out


class DemandForecaster:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                           random_state=42, n_jobs=-1)
        self.history = None
        self.mae = None

    def fit(self, series: pd.Series):
        """series: daily units sold, DatetimeIndex."""
        df = series.to_frame("y")
        X = _features(df)
        data = pd.concat([X, df["y"]], axis=1).dropna()
        split = int(len(data) * 0.85)
        train, test = data.iloc[:split], data.iloc[split:]
        self.model.fit(train.drop(columns="y"), train["y"])
        self.mae = mean_absolute_error(test["y"], self.model.predict(test.drop(columns="y")))
        self.model.fit(data.drop(columns="y"), data["y"])  # refit on everything
        self.history = series.copy()
        return self

    def predict(self, horizon: int = 30) -> pd.Series:
        """Recursive multi-step forecast."""
        hist = self.history.copy().astype(float)
        preds = {}
        for _ in range(horizon):
            next_day = hist.index[-1] + pd.Timedelta(days=1)
            tmp = pd.concat([hist, pd.Series([np.nan], index=[next_day])]).to_frame("y")
            row = _features(tmp).iloc[[-1]]
            yhat = max(float(self.model.predict(row)[0]), 0.0)
            preds[next_day] = yhat
            hist.loc[next_day] = yhat
        return pd.Series(preds, name="forecast")
