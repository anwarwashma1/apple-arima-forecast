# ARIMA forecasting - AAPL stock price
# predicting apple's closing price using an ARIMA model
# data from yahoo finance 2015-2023


# ========== importing libraries ==========

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
import scipy.stats as stats
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

sns.set_style("darkgrid")


# ========== getting the data ==========

ticker = "AAPL"
start_date = "2015-01-01"
end_date = "2023-12-31"

# multi_level_index=False or else the columns come back weird
stock_data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, multi_level_index=False)

print(stock_data.head())
print(stock_data.info())


# ========== data preprocessing ==========

# plot closing price
plt.figure(figsize=(12, 6))
plt.plot(stock_data["Close"])
plt.title("AAPL Closing Price")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.savefig("plots/closing_price.png")
plt.show()

# check for missing values
print(stock_data.isnull().sum())
stock_data = stock_data.ffill()   # fillna(method='ffill') doesnt work anymore

# log transform
# stock moves are in % not dollars so log makes the changes more even over time
df_close = stock_data["Close"]
df_log = np.log(df_close)

plt.figure(figsize=(12, 6))
plt.plot(df_log)
plt.title("Log of AAPL Closing Price")
plt.xlabel("Date")
plt.ylabel("Log Price")
plt.savefig("plots/log_price.png")
plt.show()


# ========== exploratory data analysis ==========

print(df_close.describe())

# distribution of closing prices
plt.figure(figsize=(10, 6))
sns.histplot(df_close, bins=50, kde=True)
plt.title("Distribution of Closing Prices")
plt.savefig("plots/price_distribution.png")
plt.show()

# decomposition - 252 trading days in a year
# using additive since the data is already logged
result = seasonal_decompose(df_log, model="additive", period=252)
fig = result.plot()
fig.set_size_inches(14, 10)
plt.savefig("plots/decomposition.png")
plt.show()


# ========== checking stationarity ==========

def test_stationarity(timeseries):
    rolmean = timeseries.rolling(12).mean()
    rolstd = timeseries.rolling(12).std()

    plt.figure(figsize=(12, 6))
    plt.plot(timeseries, color="blue", label="Original")
    plt.plot(rolmean, color="red", label="Rolling Mean")
    plt.plot(rolstd, color="black", label="Rolling Std")
    plt.legend()
    plt.title("Rolling Mean and Standard Deviation")
    plt.show()

    print("Results of Dickey-Fuller Test:")
    adft = adfuller(timeseries, autolag="AIC")
    print("Test Statistic:", adft[0])
    print("p-value:", adft[1])
    print("Lags Used:", adft[2])
    print("Number of Observations:", adft[3])
    for key, value in adft[4].items():
        print("Critical Value (" + key + "):", value)


test_stationarity(df_log)
# p value is way above 0.05 so its NOT stationary

# differencing
df_log_diff = df_log.diff().dropna()
test_stationarity(df_log_diff)
# p value basically 0 now -> stationary. so d = 1


# ========== model identification ==========

fig, axes = plt.subplots(1, 2, figsize=(16, 4))
plot_acf(df_log_diff, lags=40, ax=axes[0])
plot_pacf(df_log_diff, lags=40, ax=axes[1])
plt.savefig("plots/acf_pacf.png")
plt.show()


# ========== train test split ==========

train_size = int(len(df_log) * 0.9)
train_data = df_log[:train_size]
test_data = df_log[train_size:]

print("train:", train_data.index[0].date(), "to", train_data.index[-1].date())
print("test:", test_data.index[0].date(), "to", test_data.index[-1].date())

plt.figure(figsize=(12, 6))
plt.plot(train_data, label="Train")
plt.plot(test_data, label="Test")
plt.title("Train / Test Split")
plt.legend()
plt.show()


# ========== auto arima ==========

# running this on train_data only (not the whole thing) so the
# model doesnt get to "see" the test period when picking p,d,q
model_autoARIMA = auto_arima(train_data, start_p=0, start_q=0,
                             test="adf", max_p=3, max_q=3,
                             m=1, d=None, seasonal=False,
                             start_P=0, D=0, trace=True,
                             error_action="ignore",
                             suppress_warnings=True,
                             stepwise=True)

print(model_autoARIMA.summary())
print("best order:", model_autoARIMA.order)


# ========== model training ==========

# reset_index bc statsmodels cant forecast with the stock date index (gaps on weekends)
model = ARIMA(train_data.reset_index(drop=True), order=model_autoARIMA.order)
model_fit = model.fit()
print(model_fit.summary())


# ========== model diagnostics ==========

residuals = model_fit.resid[1:]   # first residual is junk
residuals.index = train_data.index[1:]

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

axes[0, 0].plot(residuals)
axes[0, 0].set_title("Residuals")

sns.histplot(residuals, kde=True, ax=axes[0, 1])
axes[0, 1].set_title("Residual Distribution")

stats.probplot(residuals, dist="norm", plot=axes[1, 0])
axes[1, 0].set_title("Q-Q Plot")

plot_acf(residuals, lags=40, ax=axes[1, 1])

plt.savefig("plots/residuals.png")
plt.show()


# ========== forecasting ==========

forecast_result = model_fit.get_forecast(steps=len(test_data))
forecast = forecast_result.predicted_mean
conf_int = forecast_result.conf_int()

# put the dates back
forecast.index = test_data.index
conf_int.index = test_data.index

# undo the log
forecast_values = np.exp(forecast)
conf_int_values = np.exp(conf_int)
actual_values = np.exp(test_data)

plt.figure(figsize=(12, 6))
plt.plot(np.exp(train_data), label="Training Data")
plt.plot(actual_values, label="Actual Price")
plt.plot(forecast_values, color="red", label="Forecast")
plt.fill_between(conf_int_values.index, conf_int_values.iloc[:, 0], conf_int_values.iloc[:, 1],
                 color="pink", alpha=0.3, label="95% Confidence Interval")
plt.title("AAPL Price Forecast")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.savefig("plots/forecast.png")
plt.show()


# ========== model evaluation ==========

mae = mean_absolute_error(actual_values, forecast_values)
mse = mean_squared_error(actual_values, forecast_values)
rmse = np.sqrt(mse)
mape = np.mean(np.abs((actual_values - forecast_values) / actual_values)) * 100

print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("MAPE:", round(mape, 2), "%")
