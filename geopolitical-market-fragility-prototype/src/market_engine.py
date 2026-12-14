"""Synthetic market data and anomaly calculations for the GMFI prototype."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


ASSET_NAMES = ["Nifty 50", "Gold", "Crude Oil", "USD/INR", "India VIX"]


def generate_synthetic_market_data(
    start: str = "2021-01-01",
    periods: int = 700,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate business-day data and a reference geopolitical-event table."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=periods)
    n = len(dates)

    returns = pd.DataFrame(index=dates)
    returns["Nifty 50"] = rng.normal(0.0005, 0.006, n)
    returns["Gold"] = rng.normal(0.0002, 0.004, n)
    returns["Crude Oil"] = rng.normal(0.0003, 0.008, n)
    returns["USD/INR"] = rng.normal(0.0001, 0.002, n)
    returns["India VIX"] = rng.normal(0.0002, 0.025, n)

    events = pd.DataFrame(
        [
            ("2022-02-24", "Russia-Ukraine conflict", 5),
            ("2023-10-07", "Middle East escalation", 4),
            ("2024-04-13", "Regional missile attack", 3),
            ("2024-10-01", "Middle East military operation", 4),
        ],
        columns=["date", "event", "intensity"],
    )
    events["date"] = pd.to_datetime(events["date"])

    for event_date, intensity in zip(events["date"], events["intensity"]):
        loc = dates.get_indexer([event_date], method="nearest")[0]
        window = slice(loc, min(loc + 12, n))
        event_positions = np.arange(loc, min(loc + 12, n))
        shock = np.exp(-np.arange(len(event_positions)) / 5.0)

        returns.iloc[event_positions, 0] -= 0.012 * shock * intensity / 5
        returns.iloc[event_positions, 1] += 0.006 * shock * intensity / 5
        returns.iloc[event_positions, 2] += 0.018 * shock * intensity / 5
        returns.iloc[event_positions, 3] += 0.004 * shock * intensity / 5
        returns.iloc[event_positions, 4] += 0.11 * shock * intensity / 5

    # Add extra high-volatility observations so charts remain legible.
    for loc in (80, 260, 440):
        if loc >= n:
            continue
        end = min(loc + 8, n)
        volatility = rng.normal(0.02, 0.004)
        returns.iloc[loc:end, :] += rng.normal(0, volatility, (end - loc, 5))

    levels = (1 + returns).cumprod() * 100
    levels["Volume"] = 40_000_000 * (1 + rng.normal(0, 0.09, n))
    levels["Volume"] = levels["Volume"].clip(lower=10_000_000)
    levels.index.name = "Date"

    return levels, events


def calculate_market_features(data: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Create returns, rolling volatility, volume stress, and anomaly features."""
    features = pd.DataFrame(index=data.index)
    asset_returns = data[ASSET_NAMES].pct_change()

    features["Nifty_Volatility"] = asset_returns["Nifty 50"].rolling(window).std() * np.sqrt(252)
    features["VIX_Level"] = data["India VIX"]
    features["Volume_Change"] = data["Volume"].pct_change().abs()
    features["Cross_Market_Volatility"] = asset_returns.std(axis=1).rolling(window).mean()

    # Empirical robust z-scores relative to the historical pre-row context.
    for column in ["Nifty_Volatility", "VIX_Level", "Volume_Change"]:
        rolling_mean = features[column].rolling(window * 4, min_periods=window).mean()
        rolling_std = features[column].rolling(window * 4, min_periods=window).std()
        features[f"{column}_Z"] = ((features[column] - rolling_mean) / rolling_std.clip(lower=1e-8)).clip(-5, 5)

    features["Z_Anomaly"] = (
        features[["Nifty_Volatility_Z", "VIX_Level_Z", "Volume_Change_Z"]].abs().mean(axis=1)
        > 2.0
    ).astype(int)

    model_columns = ["Nifty_Volatility", "VIX_Level", "Volume_Change", "Cross_Market_Volatility"]
    model_frame = features[model_columns].dropna()
    isolation = IsolationForest(n_estimators=200, contamination=0.06, random_state=42)
    labels = isolation.fit_predict(model_frame)
    features["IF_Score"] = np.nan
    features.loc[model_frame.index, "IF_Score"] = -isolation.score_samples(model_frame)
    features["IF_Anomaly"] = np.nan
    features.loc[model_frame.index, "IF_Anomaly"] = (labels == -1).astype(int)

    # Rolling cross-market Pearson correlations, represented by mean absolute pairwise change.
    returns = asset_returns.dropna()
    correlation_history = []
    for date in data.index:
        prior = returns.loc[:date].tail(window)
        if len(prior) < window:
            correlation_history.append(np.nan)
            continue
        corr = prior.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        correlation_history.append(upper.stack().mean())
    features["Cross_Market_Contagion"] = correlation_history

    return features


def percent_rank(series: pd.Series, window: int = 252) -> pd.Series:
    """Convert a series to a rolling percentile rank from 0 to 100."""
    def rank_last(values: np.ndarray) -> float:
        valid = values[~np.isnan(values)]
        if len(valid) < 5:
            return np.nan
        return 100 * (np.searchsorted(np.sort(valid), valid[-1], side="right") - 1) / max(len(valid) - 1, 1)

    return series.rolling(window, min_periods=30).apply(rank_last, raw=True)


def calculate_gmfi(features: pd.DataFrame) -> pd.DataFrame:
    """Construct the prototype Geopolitical Market Fragility Index (0-100)."""
    result = features.copy()
    result["Volatility_Score"] = percent_rank(result["Nifty_Volatility"])
    result["Liquidity_Score"] = percent_rank(result["Volume_Change"])
    result["Contagion_Score"] = percent_rank(result["Cross_Market_Contagion"])

    weights = {"Volatility": 0.40, "Liquidity": 0.25, "Contagion": 0.35}
    result["GMFI"] = (
        weights["Volatility"] * result["Volatility_Score"]
        + weights["Liquidity"] * result["Liquidity_Score"]
        + weights["Contagion"] * result["Contagion_Score"]
    ).clip(0, 100)

    result["Stress_Level"] = pd.cut(
        result["GMFI"],
        bins=[-1, 20, 40, 60, 80, 101],
        labels=["Normal", "Mild", "Moderate", "Severe", "Extreme"],
    )
    return result
