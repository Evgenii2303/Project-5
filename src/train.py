import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
import torch
import torch.nn as nn

from sklearn.metrics import (
    mean_absolute_percentage_error,
    mean_absolute_error,
    mean_squared_error
)

COUNTRY = "China"
FORECAST = 5


# =========================
# Метрики
# =========================
def smape(y, yhat):
    return 100*np.mean(2*np.abs(yhat-y)/(np.abs(y)+np.abs(yhat)))

def evaluate(y, yhat):
    return {
        "MAPE": mean_absolute_percentage_error(y, yhat),
        "SMAPE": smape(y, yhat),
        "MAE": mean_absolute_error(y, yhat),
        "RMSE": np.sqrt(mean_squared_error(y, yhat))
    }


# =========================
# Загрузка данных
# =========================
raw = pd.read_csv("data/wheat.csv")

print("Columns:", raw.columns)

df = raw[raw['Entity'] == COUNTRY][['Year', 'Wheat - Production (tonnes)']]
df.columns = ['Year', 'Value']

df = df.sort_values('Year')

print("Data points:", len(df))

series = df['Value'].values

train = series[:-FORECAST]
test = series[-FORECAST:]

os.makedirs("results", exist_ok=True)


# =========================
# ARIMA baseline
# =========================
arima = ARIMA(train, order=(2,1,2)).fit()
arima_pred = arima.forecast(steps=FORECAST)

plt.plot(series, label="history")
plt.plot(range(len(train), len(train)+FORECAST), arima_pred, label="ARIMA")
plt.legend()
plt.savefig("results/arima.png")
plt.close()

arima_metrics = evaluate(test, arima_pred)


# =========================
# Prophet + NN
# =========================
df_prophet = df.copy()
df_prophet.columns = ['ds','y']
df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], format="%Y")

train_df = df_prophet[:-FORECAST]

m = Prophet(yearly_seasonality=True)
m.fit(train_df)

future = m.make_future_dataframe(periods=FORECAST, freq='YE')
forecast = m.predict(future)

prophet_pred = forecast['yhat'].values

residuals = train_df['y'].values - prophet_pred[:-FORECAST]

X = torch.tensor(np.arange(len(residuals)).reshape(-1,1), dtype=torch.float32)
y = torch.tensor(residuals.reshape(-1,1), dtype=torch.float32)

net = nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
)

opt = torch.optim.Adam(net.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

for _ in range(500):
    pred = net(X)
    loss = loss_fn(pred, y)
    opt.zero_grad()
    loss.backward()
    opt.step()

future_X = torch.tensor(
    np.arange(len(residuals), len(residuals)+FORECAST).reshape(-1,1),
    dtype=torch.float32
)

nn_pred = net(future_X).detach().numpy().flatten()

hybrid_pred = prophet_pred[-FORECAST:] + nn_pred

plt.plot(series, label="history")
plt.plot(range(len(train), len(train)+FORECAST), hybrid_pred, label="Hybrid")
plt.legend()
plt.savefig("results/prophet_hybrid.png")
plt.close()

hybrid_metrics = evaluate(test, hybrid_pred)


# =========================
# Сравнение
# =========================
results = pd.DataFrame({
    "ARIMA": arima_metrics,
    "Hybrid": hybrid_metrics
})

results.to_csv("results/metrics.csv")

print("\n=== METRICS ===")
print(results)
print("\nDone → смотри папку results/")
