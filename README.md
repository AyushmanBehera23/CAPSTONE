# Predictive Safety Shield for Reinforcement Learning-Based Battery Energy Storage in the Indian Electricity Market

## What is the Project?

This project proposes a **safe Reinforcement Learning (RL) framework for Battery Energy Storage System (BESS) management** using real-world electricity market data from the **Indian Energy Exchange (IEX)**.

As solar and wind energy adoption grows, electricity grids face increasing variability in generation and prices. Battery Energy Storage Systems help balance the grid by charging when electricity is inexpensive or abundant and discharging when prices or demand are high. While Reinforcement Learning can learn optimal charging, holding, and discharging policies from historical Market Clearing Price (MCP) data, a standard RL agent may choose economically attractive actions that violate physical battery constraints—such as minimum/maximum State of Charge (SoC) or charging/discharging power limits.

To address this, the project introduces a **Predictive Safety Shield** that sits between the RL agent and the BESS:

```text
Historical IEX Data (Timestamp, MCP, Market Features)
        │
        ▼
Price Forecasting Model (e.g., ARIMA / Random Forest / XGBoost / LSTM)
        │
        ▼
RL Agent (Charge / Hold / Discharge)
        │
        ▼
Predictive Safety Shield
   ├── SAFE   ──► Execute Action ──► BESS ──► Updated SoC
   └── UNSAFE ──► Modify Action  ──► BESS ──► Updated SoC
```

Unlike a conventional reactive safety check that only verifies whether an action is valid right now, the **Predictive Safety Shield** evaluates whether a proposed action could lead to a **future constraint violation** and modifies unsafe actions before execution.

---

## Objectives of the Project

The central research question is:
> *How can Reinforcement Learning be used to optimize battery charging and discharging decisions using Indian electricity-market data while ensuring that the learned policy does not violate battery operating constraints?*

The project addresses two primary objectives simultaneously:

1. **Economic Objective**
   - Maximize long-term energy-market arbitrage profit and reduce energy costs by learning when to charge, hold, or discharge based on current and forecasted IEX Market Clearing Prices (MCP).

2. **Safety Objective**
   - Maintain the BESS strictly within safe operating limits (minimum/maximum SoC, charging/discharging power limits, and efficiency/degradation considerations) by intercepting and correcting unsafe RL actions before execution.

### Supporting Technical Objectives
- **IEX Data Pipeline & Price Forecasting:** Collect, clean, merge, and analyze historical IEX Day-Ahead Market (DAM) data (`2018–2026`), and build forecasting models (starting with ARIMA and Random Forest) to predict future MCP.
- **Simulated BESS Environment:** Model realistic battery dynamics (capacity, SoC bounds, power limits, and charging/discharging efficiency) for RL training and evaluation.
- **RL Policy & Safety Shield Integration:** Train an RL agent (e.g., PPO/SAC) informed by market prices and forecasts, coupled with the Predictive Safety Shield.
- **Comparative Evaluation:** Benchmark the proposed **Price Forecast + RL + Predictive Safety Shield** pipeline against Rule-Based Control, Forecasting + Rule-Based Control, Standard RL, and reactive Safe RL across both economic metrics (profit, revenue, charging cost) and safety metrics (SoC violations, unsafe actions, shield interventions).

---

## Repository Structure

```text
IEX_Battery_Research/
├── data/
│   ├── raw/                  # Raw IEX DAM Excel datasets (2018–2026)
│   └── processed/            # Cleaned and merged CSV dataset
├── src/                      # Data inspection, cleaning, EDA, time series analysis, and MCP forecasting scripts (ARIMA, Random Forest)
├── models/                   # Trained model artifacts (excluded from Git if >100 MB)
├── results/                  # Evaluation plots and prediction outputs
└── README.md
```

---

## Implemented Forecasting Models

- **ARIMA (`src/arima_model.py`):** Resamples 15-minute IEX MCP data to daily average MCP, applies an 80:20 chronological train-test split, and fits an `ARIMA(2, 1, 2)` baseline model. Evaluates MAE, RMSE, and $R^2$, saving forecasts to `results/arima_predictions.csv` and visualization to `results/arima_actual_vs_predicted.png`.
- **Random Forest (`src/random_forest_model.py`, `src/evaluate_random_forest.py`):** Trains and evaluates a Random Forest regressor for 15-minute MCP forecasting, saving predictions to `results/random_forest_predictions.csv` and visualization to `results/random_forest_actual_vs_predicted.png`.

### Model Evaluation Results

| Model | Granularity | Test Samples | MAE (Rs/MWh) | RMSE (Rs/MWh) | R² Score |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **ARIMA (2, 1, 2)** | Daily Average MCP | 649 | 1141.72 | 1467.10 | -0.0074 |
| **Random Forest** | 15-Minute MCP | 46,584 | 405.77 | 858.52 | 0.9264 |

---

## Time Series Analysis (`src/time_series_analysis.py`)

Analyzes the historical IEX Market Clearing Price (MCP) series across trend, seasonality, stationarity, and autocorrelation:
- **Trend Analysis:** Daily average MCP with a 30-day rolling average (`results/tsa_trend_analysis.png`).
- **Seasonal Decomposition:** Additive decomposition on 2025 15-minute data with a daily period of 96 intervals (`results/tsa_seasonal_decomposition.png`).
- **Stationarity Test (ADF):** Augmented Dickey-Fuller test on daily average MCP (`results/tsa_statistical_summary.csv`).
- **ACF & PACF Analysis:** Autocorrelation and partial autocorrelation up to 60 lags (`results/tsa_acf_pacf.png`).

### Statistical Summary

| Metric | Value |
| :--- | ---: |
| **Total 15-minute records** | 311,232 |
| **Daily observations** | 3,242 |
| **ADF Statistic** | -5.2289 |
| **ADF p-value** | 7.67e-06 |
| **ADF Used Lags** | 29 |
| **ADF Observations** | 3,212 |
| **Stationarity Conclusion** | Stationary ($p < 0.05$, reject null hypothesis) |
