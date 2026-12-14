# Geopolitical Market Fragility Prototype

An interactive Streamlit prototype demonstrating a Geopolitical Market Fragility Index (GMFI) using synthetic market data.

## Features

- Synthetic Nifty 50, Gold, Crude Oil, USD/INR, India VIX and volume data
- Z-score and Isolation Forest anomaly baselines
- Rolling cross-market correlation contagion measure
- 0–100 GMFI combining volatility, liquidity and contagion scores
- Interactive event, market, anomaly and methodology views
- Chronological synthetic reference-event alignment

## Setup

```powershell
cd "geopolitical-market-fragility-prototype"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit.

## Research Position

This prototype illustrates the proposed framework and should not be treated as a validated forecasting or risk-management system. It uses synthetic data, and the component thresholds have not undergone empirical calibration or out-of-sample testing.

## Suggested Next Step

Replace synthetic data with downloaded market history and a documented geopolitical-event dataset. Add chronological train/test evaluation, false-alarm rate, detection delay and precision/recall reporting.
