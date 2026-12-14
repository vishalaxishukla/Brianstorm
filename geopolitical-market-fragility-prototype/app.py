import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.market_engine import (  # noqa: E402
    ASSET_NAMES,
    calculate_gmfi,
    calculate_market_features,
    generate_synthetic_market_data,
)


st.set_page_config(page_title="Geopolitical Market Fragility", layout="wide")
st.title("Geopolitical Market Fragility Prototype")
st.caption("Synthetic research dashboard • Demonstration only — not financial advice")

with st.sidebar:
    st.header("Controls")
    seed = st.number_input("Synthetic data seed", min_value=1, max_value=9999, value=42, step=1)
    periods = st.slider("Observation days", min_value=300, max_value=1000, value=700, step=50)
    rolling_window = st.slider("Rolling window (days)", min_value=10, max_value=60, value=20, step=5)

    st.divider()
    st.subheader("GMFI weights")
    volatility_weight = st.slider("Volatility", 0.0, 1.0, 0.40, 0.05)
    liquidity_weight = st.slider("Liquidity", 0.0, 1.0, 0.25, 0.05)
    contagion_weight = st.slider("Contagion", 0.0, 1.0, 0.35, 0.05)
    weight_total = volatility_weight + liquidity_weight + contagion_weight

market, events = generate_synthetic_market_data(periods=periods, seed=seed)
features = calculate_market_features(market, window=rolling_window)
score = calculate_gmfi(features)

# Apply sidebar weights without changing the engine's public default formula.
if weight_total > 0:
    normalized = pd.Series({
        "Volatility": volatility_weight / weight_total,
        "Liquidity": liquidity_weight / weight_total,
        "Contagion": contagion_weight / weight_total,
    })
    score["GMFI"] = (
        normalized["Volatility"] * score["Volatility_Score"]
        + normalized["Liquidity"] * score["Liquidity_Score"]
        + normalized["Contagion"] * score["Contagion_Score"]
    ).clip(0, 100)
    score["Stress_Level"] = pd.cut(
        score["GMFI"], bins=[-1, 20, 40, 60, 80, 101],
        labels=["Normal", "Mild", "Moderate", "Severe", "Extreme"],
    )

latest = score.iloc[-1]
col1, col2, col3, col4 = st.columns(4)
col1.metric("GMFI", f"{latest['GMFI']:.1f}/100", latest["Stress_Level"])
col2.metric("Volatility score", f"{latest['Volatility_Score']:.1f}")
col3.metric("Liquidity score", f"{latest['Liquidity_Score']:.1f}")
col4.metric("Contagion score", f"{latest['Contagion_Score']:.1f}")

return_data = market[ASSET_NAMES].pct_change()
market_tab, anomaly_tab, contagion_tab, events_tab, methodology_tab = st.tabs(
    ["Market", "Anomalies", "Contagion", "Reference Events", "Methodology"]
)

with market_tab:
    normalized = market[ASSET_NAMES].div(market[ASSET_NAMES].iloc[0]) * 100
    fig = px.line(normalized, title="Normalized Asset Levels")
    fig.update_layout(yaxis_title="Index (start = 100)", legend_title="Asset")
    for _, event in events.iterrows():
        fig.add_vline(x=event["date"], line_dash="dot", opacity=0.45,
                      annotation_text=event["event"])
    st.plotly_chart(fig, use_container_width=True)

    volume_fig = px.area(market, y="Volume", title="Synthetic Trading Volume")
    st.plotly_chart(volume_fig, use_container_width=True)

with anomaly_tab:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=score.index, y=score["GMFI"], mode="lines", name="GMFI"))
    for _, event in events.iterrows():
        fig.add_vline(x=event["date"], line_dash="dot", opacity=0.45)
    fig.update_layout(title="GMFI Over Time", yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    comparison = pd.DataFrame(index=score.index)
    comparison["Z-score baseline"] = (score["Z_Anomaly"] * 100)
    comparison["Isolation Forest"] = (score["IF_Anomaly"] * 100)
    st.plotly_chart(
        px.line(comparison, title="Binary Anomaly Signals (100 = anomaly)"),
        use_container_width=True,
    )

with contagion_tab:
    fig = px.line(score, y="Cross_Market_Contagion", title="Rolling Mean Absolute Cross-Market Correlation")
    fig.update_layout(yaxis_title="Mean |correlation|")
    st.plotly_chart(fig, use_container_width=True)

    corr = return_data.tail(rolling_window).corr()
    st.plotly_chart(
        px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                  title=f"Recent {rolling_window}-Day Correlation Matrix"),
        use_container_width=True,
    )

with events_tab:
    event_rows = events.copy()
    event_rows["GMFI at nearest date"] = event_rows["date"].apply(
        lambda date: score.loc[score.index.get_indexer([date], method="nearest")[0], "GMFI"]
    ).round(1)
    st.dataframe(event_rows, use_container_width=True, hide_index=True)
    st.info("Reference events are used to evaluate visual alignment, not to label or train the anomaly models.")

with methodology_tab:
    st.markdown("""
### GMFI construction

- **Volatility stress:** rolling percentile rank of annualized 20-day Nifty volatility.
- **Liquidity stress:** rolling percentile rank of absolute daily trading-volume change.
- **Contagion stress:** rolling percentile rank of mean absolute pairwise asset correlation.
- **GMFI:** weighted sum of the three component scores, scaled to 0–100.

### Interpretation

| GMFI range | Prototype condition |
|---|---|
| 0–20 | Normal |
| 21–40 | Mild |
| 41–60 | Moderate |
| 61–80 | Severe |
| 81–100 | Extreme |

This is a prototype: the market series are synthetic, event labels are illustrative, percentile thresholds are not empirically calibrated, and GMFI values should not be interpreted as real-world risk estimates.
""")
