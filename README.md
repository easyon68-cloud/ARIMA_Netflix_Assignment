# ARIMA_Netflix_Assignment

# 📈 Netflix (NFLX) Stock Price Forecasting with ARIMA

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-ARIMA%20%2F%20SARIMA-orange)](https://www.statsmodels.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/netflix-arima-forecasting/blob/main/notebooks/Netflix_Stock_ARIMA.ipynb)

Time-series forecasting of Netflix's daily adjusted closing price (Dec 2015 – Dec 2019) using **ARIMA** and **SARIMA**: stationarity testing, ACF/PACF-based model selection, chronological train/test evaluation, residual diagnostics and a 30-trading-day future forecast with confidence intervals.

> ⚠️ **Educational project only. Nothing here is investment advice.**

---

## 📊 Dashboard

![Dashboard](images/00_dashboard.png)

| Metric | Value |
|---|---|
| Data | 1,007 trading days (16-Dec-2015 → 16-Dec-2019) |
| Price | $122.64 → peak ≈ $420 (mid-2018) → $304.21 |
| Split | 80 % train (805 days) / 20 % test (202 days), chronological |
| Final model | ARIMA(2,1,2), chosen on training data only |
| Test RMSE, multi-step (≈ 200 days) | **$48.22** (naive: $48.28) |
| Test RMSE, one-step-ahead | **$6.79** (naive "yesterday": $6.71) |
| 30-day forecast | **$304.47**, 95 % CI $237.86 – $371.09 |

---

## 🔑 Key Findings

1. **The series is non-stationary; d = 1.** ADF p-value on the price is 0.72; after one difference it is ≈ 0 (KPSS agrees). A second difference is not needed.
2. **Daily changes behave like white noise (random walk).** ACF/PACF of the differenced series stay almost entirely inside the confidence band, pointing to a very simple model. AIC and `auto_arima` choose **ARIMA(2,1,2)**; BIC prefers **(0,1,0)**; the models are nearly equivalent.
3. **ARIMA does not beat the naive baseline.** Multi-step RMSE is $48.22 vs $48.28 naive; one-step RMSE is $6.79 vs $6.71. This is a property of the data (efficient-market-like behaviour), not a coding error.
4. **The test period was a trend reversal.** The price peaked near $420 in mid-2018, and the test period (Mar–Dec 2019) fell from ≈ $358 to ≈ $300, while a d = 1 ARIMA projects a flat line.
5. **Residuals are acceptable but not perfect.** Mean ≈ 0, no strong autocorrelation, but Ljung-Box p ≈ 0.04 (lags 10 and 20, borderline) and heavy tails (kurtosis ≈ 8, Jarque-Bera p ≈ 0) with volatility clustering. ARIMA's constant-variance assumption is violated, so its confidence intervals are only approximate.
6. **Weak weekly effect, no practical gain from SARIMA.** The lag-5 spike in the ACF shows a slight trading-week pattern; SARIMA(s=5) lowers the training AIC by ≈ 48 points but the test RMSE barely changes ($48.04 vs $48.22).
7. **Uncertainty grows fast.** The 30-day forecast is essentially flat and its 95 % band widens from ±$12 to about ±$66.

### Model comparison (test set)

| Model | MAE | MSE | RMSE | MAPE % |
|---|---|---|---|---|
| ARIMA(2,1,2) multi-step | 37.68 | 2325.53 | 48.22 | 12.71 |
| Naive (last train value) | 37.71 | 2330.78 | 48.28 | 12.72 |
| ARIMA(2,1,2) one-step-ahead | 5.08 | 46.10 | 6.79 | 1.57 |
| Naive one-step (yesterday) | 5.03 | 45.00 | 6.71 | 1.55 |
| SARIMA(s=5) multi-step | 37.56 | 2307.80 | 48.04 | 12.67 |

Full tables: [`results/model_comparison.csv`](results/model_comparison.csv), [`results/future_forecast.csv`](results/future_forecast.csv).

---

## 🖼️ Visuals

| | |
|---|---|
| **Price & volume** ![](images/01_price_volume.png) | **Rolling mean / volatility** ![](images/02_rolling_stats.png) |
| **Decomposition** ![](images/03_decomposition.png) | **Original vs differenced series** ![](images/04_differencing.png) |
| **ACF / PACF** ![](images/05_acf_pacf.png) | **Train / test split** ![](images/06_train_test_split.png) |
| **Test-set forecast** ![](images/07_test_forecast.png) | **Residual diagnostics** ![](images/08_residual_diagnostics.png) |
| **One-step-ahead forecast** ![](images/09_one_step_forecast.png) | **ARIMA vs SARIMA** ![](images/10_arima_vs_sarima.png) |

**Future forecast (30 trading days)**
![](images/11_future_forecast.png)

---

## 🧭 Methodology

1. **Load & clean** – parse dates, sort chronologically, check missing values/duplicates (none). `Adj Close` is the target (identical to `Close` in this file).
2. **EDA** – price/volume, rolling mean & std, seasonal decomposition.
3. **Stationarity** – ADF and KPSS on levels, 1st and 2nd differences → d = 1.
4. **Model selection** – ACF/PACF, `auto_arima` and an AIC/BIC grid, **on training data only** (no leakage).
5. **Fit & forecast** – ARIMA on the 80 % training set; multi-step forecast with 95 % CI for the test set.
6. **Evaluation** – MAE, MSE, RMSE, MAPE against a naive baseline; plus one-step-ahead forecasts.
7. **Diagnostics** – residual plot, histogram, Q-Q, ACF, Ljung-Box, Jarque-Bera.
8. **SARIMA** – tested with a justified seasonal period (s = 5, one trading week).
9. **Future forecast** – refit on all data; 30 trading days (US holidays skipped) with 95 % CI.

## ✅ Strengths, ⚠️ Limitations, 🚀 Next steps

* **Strengths:** simple, interpretable, fast, gives confidence intervals, good baseline.
* **Limitations:** linear model; constant-variance assumption violated (volatility clustering, fat tails); uses price history only (no earnings, news, market data); cannot beat the naive forecast on random-walk data.
* **Next steps:** ARIMA-GARCH for volatility, log-returns modelling, ARIMAX/SARIMAX with exogenous variables, Prophet / LSTM / XGBoost, rolling-origin cross-validation.

---

## 📁 Repository Structure

```
netflix-arima-forecasting/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   └── NFLX.csv                      # Kaggle: jainshukal/netflix-stock-price
├── notebooks/
│   └── Netflix_Stock_ARIMA.ipynb     # full analysis (outputs included)
├── src/
│   └── make_dashboard.py             # rebuilds results CSVs + dashboard image
├── results/
│   ├── model_comparison.csv
│   └── future_forecast.csv
└── images/                           # figures used in this README
```

## ▶️ How to Run

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/netflix-arima-forecasting.git
cd netflix-arima-forecasting
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook notebooks/Netflix_Stock_ARIMA.ipynb   # run all cells
python src/make_dashboard.py                           # (optional) regenerate dashboard + CSVs
```

The notebook finds the data automatically (`../data/NFLX.csv`), so it also runs in Google Colab after cloning the repository.

## 📚 Data Source

Kaggle – [Netflix Stock Price](https://www.kaggle.com/datasets/jainshukal/netflix-stock-price/data).

## 📄 License

MIT – see [LICENSE](LICENSE).
