import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

REQUIRED = {"date", "product_id", "units_sold"}

def prepare_sales(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError("CSV must contain columns: date, product_id, units_sold. Missing: " + ", ".join(sorted(missing)))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce")
    df = df.dropna(subset=["date", "product_id", "units_sold"])
    df["units_sold"] = df["units_sold"].clip(lower=0)
    daily = (df.groupby(["product_id", "date"], as_index=False)["units_sold"].sum()
               .sort_values(["product_id", "date"]))
    return daily

def _features(s):
    x = pd.DataFrame({"y": s.astype(float)})
    for lag in (1, 2, 7, 14, 28):
        x[f"lag_{lag}"] = x["y"].shift(lag)
    x["roll7"] = x["y"].shift(1).rolling(7).mean()
    x["dow"] = x.index.dayofweek
    x["month"] = x.index.month
    return x.dropna()

def forecast_product(daily, product_id, horizon=7):
    part = daily[daily.product_id.astype(str) == str(product_id)].sort_values("date")
    s = part.set_index("date")["units_sold"].asfreq("D", fill_value=0)
    if len(s) < 35:
        raise ValueError(f"Product {product_id} has {len(s)} daily records. At least 35 days are recommended.")
    feat = _features(s)
    X, y = feat.drop(columns="y"), feat["y"]
    model = RandomForestRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(X, y)
    history = s.copy()
    preds = []
    for _ in range(int(horizon)):
        row = {
            "lag_1": history.iloc[-1], "lag_2": history.iloc[-2],
            "lag_7": history.iloc[-7], "lag_14": history.iloc[-14],
            "lag_28": history.iloc[-28], "roll7": history.iloc[-7:].mean(),
            "dow": (history.index[-1] + pd.Timedelta(days=1)).dayofweek,
            "month": (history.index[-1] + pd.Timedelta(days=1)).month,
        }
        value = max(0.0, float(model.predict(pd.DataFrame([row]))[0]))
        next_date = history.index[-1] + pd.Timedelta(days=1)
        preds.append({"date": next_date, "predicted_units": round(value, 2)})
        history.loc[next_date] = value
    return pd.DataFrame(preds)

def evaluate_holdout(daily, product_id, test_days=7):
    part = daily[daily.product_id.astype(str) == str(product_id)].sort_values("date")
    s = part.set_index("date")["units_sold"].asfreq("D", fill_value=0)
    if len(s) < 42:
        return None
    train, test = s.iloc[:-test_days], s.iloc[-test_days:]
    feat = _features(train)
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(feat.drop(columns="y"), feat["y"])
    hist = train.copy()
    preds=[]
    for _ in range(test_days):
        next_date=hist.index[-1]+pd.Timedelta(days=1)
        row={"lag_1":hist.iloc[-1],"lag_2":hist.iloc[-2],"lag_7":hist.iloc[-7],
             "lag_14":hist.iloc[-14],"lag_28":hist.iloc[-28],"roll7":hist.iloc[-7:].mean(),
             "dow":next_date.dayofweek,"month":next_date.month}
        val=max(0,float(model.predict(pd.DataFrame([row]))[0]))
        preds.append(val); hist.loc[next_date]=val
    mae=mean_absolute_error(test.values,preds)
    rmse=float(np.sqrt(mean_squared_error(test.values,preds)))
    return {"MAE":round(float(mae),3),"RMSE":round(rmse,3)}
