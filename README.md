# Predictive Safety Shield for Reinforcement Learning-Based Battery Energy Storage in the Indian Electricity Market

## What is the Project?

This project proposes a **safe Reinforcement Learning (RL) framework for Battery Energy Storage System (BESS) management** using real-world electricity market data from the **Indian Energy Exchange (IEX)**.

As solar and wind energy adoption grows, electricity grids face increasing variability in generation and prices. Battery Energy Storage Systems help balance the grid by charging when electricity is inexpensive or abundant and discharging when prices or demand are high. While Reinforcement Learning can learn optimal charging, holding, and discharging policies from historical Market Clearing Price (MCP) data, a standard RL agent may choose economically attractive actions that violate physical battery constraints—such as minimum/maximum State of Charge (SoC) or charging/discharging power limits.

To address this, the project introduces a **Predictive Safety Shield** that sits between the RL agent and the BESS:

```text
Historical IEX Data (Timestamp, MCP, Market Features)
        │
        ▼
Price Forecasting Model (e.g., Random Forest / XGBoost / LSTM)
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
- **IEX Data Pipeline & Price Forecasting:** Collect, clean, merge, and analyze historical IEX Day-Ahead Market (DAM) data (`2018–2026`), and build forecasting models (starting with Random Forest) to predict future MCP.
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
├── src/                      # Data inspection, cleaning, EDA, and Random Forest MCP forecasting scripts
├── models/                   # Trained model artifacts (excluded from Git if >100 MB)
├── results/                  # Evaluation plots and prediction outputs
└── README.md
```
