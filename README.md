# AAPL ARIMA Forecast

Using an ARIMA model to forecast Apple's (AAPL) stock price. My first time series project.

## What it does

- downloads AAPL daily prices from 2015-2023 using yfinance
- takes the log of the closing price
- checks stationarity with the ADF test, differences the data once
- looks at ACF/PACF plots and uses auto_arima to pick (p, d, q)
- trains on the first 90% of the data and forecasts the last 10% (Feb - Dec 2023)
- checks residuals and calculates error metrics

## Results

auto_arima picked ARIMA(0, 1, 1)

- MAE: $22.83
- RMSE: $25.97
- MAPE: 12.68%

![forecast](plots/forecast.png)

The forecast ends up being pretty much a flat line at the last price. From what I read this is normal for stocks since daily returns are close to random, so ARIMA basically just predicts "tomorrow = today". The actual price did stay inside the confidence interval though.

## Notes

- I ran auto_arima on just the training data instead of the full dataset so the test data doesn't affect which model gets picked
- some of the original code didn't work with newer library versions (fillna(method='ffill'), the yfinance columns, forecasting with a date index) so I had to change those
- the residuals have fat tails, might try a GARCH model next

## How to run

```
pip install -r requirements.txt
python arima_forecast.py
```
