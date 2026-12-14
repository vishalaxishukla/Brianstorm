import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.market_engine import calculate_gmfi, calculate_market_features, generate_synthetic_market_data


def test_synthetic_data_and_scores_are_valid():
    market, events = generate_synthetic_market_data(periods=350, seed=7)
    features = calculate_market_features(market, window=20)
    score = calculate_gmfi(features)

    assert len(market) == 350
    assert len(events) == 4
    assert score["GMFI"].dropna().between(0, 100).all()
    assert {"GMFI", "Volatility_Score", "Liquidity_Score", "Contagion_Score"}.issubset(score.columns)


def test_isolation_forest_output_is_binary():
    market, _ = generate_synthetic_market_data(periods=350, seed=7)
    features = calculate_market_features(market, window=20)

    labels = features["IF_Anomaly"].dropna().unique()
    assert set(labels).issubset({0.0, 1.0})
