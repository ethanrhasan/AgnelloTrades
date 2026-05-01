from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch
import yfinance as yf


APP_TITLE = "AgnelloTrades"
DEFAULT_TICKER = "AAPL"
MODEL_ID = "google/timesfm-2.5-200m-pytorch"


@dataclass(frozen=True)
class ForecastResult:
    point: np.ndarray
    lower: np.ndarray | None
    upper: np.ndarray | None


st.set_page_config(page_title=APP_TITLE, page_icon="📈", layout="wide")


def normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper()


@st.cache_data(show_spinner=False, ttl=60 * 60)
def fetch_close_prices(ticker: str, years: int) -> pd.DataFrame:
    end = date.today() + timedelta(days=1)
    start = end - timedelta(days=365 * years)
    raw = yf.download(
        ticker,
        start=start.isoformat(),
        end=end.isoformat(),
        progress=False,
        auto_adjust=True,
    )

    if raw.empty or "Close" not in raw:
        return pd.DataFrame(columns=["date", "close"])

    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    data = close.dropna().rename("close").reset_index()
    data.columns = ["date", "close"]
    data["date"] = pd.to_datetime(data["date"]).dt.tz_localize(None)
    return data


@st.cache_resource(show_spinner="Loading TimesFM model. The first run can take a few minutes...")
def load_timesfm_model(max_context: int, max_horizon: int):
    import timesfm
    from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch


    try:
        import torch

        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    model = TimesFM_2p5_200M_torch.from_pretrained(MODEL_ID)

    model.compile(
        timesfm.ForecastConfig(
            max_context=max_context,
            max_horizon=max_horizon,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
    )
    return model


def extract_uncertainty(quantiles: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    if quantiles.ndim != 3 or quantiles.shape[2] < 10:
        return None, None

    # TimesFM 2.5 returns [mean, q10, q20, ..., q90].
    lower = quantiles[0, :, 1]
    upper = quantiles[0, :, 9]
    return lower, upper


def forecast_prices(series: Iterable[float], horizon: int, max_context: int) -> ForecastResult:
    values = np.asarray(list(series), dtype=np.float32)
    model = load_timesfm_model(max_context=max_context, max_horizon=max(horizon, 32))
    point_forecast, quantile_forecast = model.forecast(horizon=horizon, inputs=[values])
    lower, upper = extract_uncertainty(np.asarray(quantile_forecast))
    return ForecastResult(point=np.asarray(point_forecast)[0], lower=lower, upper=upper)


def next_business_dates(last_date: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    return pd.bdate_range(last_date + pd.offsets.BDay(1), periods=horizon)


def make_forecast_frame(last_date: pd.Timestamp, result: ForecastResult) -> pd.DataFrame:
    dates = next_business_dates(last_date, len(result.point))
    frame = pd.DataFrame({"date": dates, "forecast": result.point})
    if result.lower is not None and result.upper is not None:
        frame["lower"] = result.lower
        frame["upper"] = result.upper
    return frame


def plot_forecast(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    ticker: str,
    actual: pd.DataFrame | None = None,
) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history["date"],
            y=history["close"],
            mode="lines",
            name="Historical close",
            line=dict(color="#2563eb", width=2),
        )
    )

    if {"lower", "upper"}.issubset(forecast.columns):
        fig.add_trace(
            go.Scatter(
                x=list(forecast["date"]) + list(forecast["date"])[::-1],
                y=list(forecast["upper"]) + list(forecast["lower"])[::-1],
                fill="toself",
                fillcolor="rgba(245, 158, 11, 0.20)",
                line=dict(color="rgba(245, 158, 11, 0)"),
                hoverinfo="skip",
                name="80% interval",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["forecast"],
            mode="lines+markers",
            name="TimesFM forecast",
            line=dict(color="#f97316", width=3),
            marker=dict(size=5),
        )
    )

    if actual is not None and not actual.empty:
        fig.add_trace(
            go.Scatter(
                x=actual["date"],
                y=actual["close"],
                mode="lines+markers",
                name="Actual hidden close",
                line=dict(color="#16a34a", width=2, dash="dot"),
                marker=dict(size=5),
            )
        )

    fig.update_layout(
        title=f"{ticker} daily close price forecast",
        xaxis_title="Date",
        yaxis_title="Adjusted close price",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=80, b=20),
    )
    return fig


def backtest_metrics(actual: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    paired = pd.DataFrame(
        {
            "actual": actual["close"].to_numpy(),
            "forecast": forecast["forecast"].iloc[: len(actual)].to_numpy(),
        }
    )
    paired["error"] = paired["forecast"] - paired["actual"]
    paired["absolute_error"] = paired["error"].abs()
    paired["absolute_percentage_error"] = paired["absolute_error"] / paired["actual"].abs()

    mae = paired["absolute_error"].mean()
    rmse = np.sqrt(np.square(paired["error"]).mean())
    mape = paired["absolute_percentage_error"].replace([np.inf, -np.inf], np.nan).mean() * 100
    return pd.DataFrame(
        [
            {"Metric": "MAE", "Value": mae},
            {"Metric": "RMSE", "Value": rmse},
            {"Metric": "MAPE", "Value": mape},
        ]
    )


def naive_forecast(last_value: float, horizon: int) -> np.ndarray:
    return np.repeat(last_value, horizon)

def render_disclaimer() -> None:
    st.warning(
        "Educational use only. This app is not financial, investment, tax, or legal advice. "
        "Forecasts can be wrong, markets are volatile, and you should not trade or invest based "
        "only on this tool."
    )


def main() -> None:
    st.title(APP_TITLE)
    st.caption("Zero-shot daily close price forecasts using yfinance data and Google Research TimesFM.")
    render_disclaimer()

    with st.sidebar:
        st.header("Inputs")
        ticker = normalize_ticker(st.text_input("Ticker", value=DEFAULT_TICKER))
        horizon = st.slider("Forecast horizon, trading days", min_value=5, max_value=120, value=30, step=5)
        years = st.slider("Historical lookback, years", min_value=1, max_value=10, value=5)
        max_context = st.select_slider("TimesFM context window", options=[256, 512, 1024, 2048, 4096], value=1024)

        st.divider()
        backtest = st.toggle("Backtest mode", value=False)
        hidden_days = st.slider("Hide last N trading days", min_value=5, max_value=120, value=30, step=5)

        run = st.button("Run forecast", type="primary", use_container_width=True)

    if not run:
        st.info("Enter a ticker and run a forecast to begin.")
        return

    if not ticker:
        st.error("Please enter a ticker symbol.")
        return

    prices = fetch_close_prices(ticker, years)
    if prices.empty:
        st.error(f"No daily close price data found for {ticker}. Check the ticker and try again.")
        return

    if len(prices) < max(60, horizon + hidden_days + 5):
        st.error("Not enough history for this configuration. Increase the lookback or reduce the horizon/backtest size.")
        return

    if backtest:
        actual = prices.tail(hidden_days).reset_index(drop=True)
        train = prices.iloc[:-hidden_days].reset_index(drop=True)
        effective_horizon = hidden_days
    else:
        actual = None
        train = prices
        effective_horizon = horizon

    with st.spinner("Running TimesFM forecast..."):
        result = forecast_prices(train["close"], effective_horizon, max_context)

    forecast = make_forecast_frame(train["date"].iloc[-1], result)

    if backtest:
        forecast["naive"] = naive_forecast(train["close"].iloc[-1], len(forecast))

    st.plotly_chart(plot_forecast(train, forecast, ticker, actual), use_container_width=True)

    if backtest and actual is not None:
        st.subheader("Backtest results")
        metrics = backtest_metrics(actual, forecast)
        cols = st.columns(3)
        for col, row in zip(cols, metrics.itertuples(index=False), strict=True):
            suffix = "%" if row.Metric == "MAPE" else ""
            col.metric(row.Metric, f"{row.Value:,.2f}{suffix}")

        comparison = actual[["date", "close"]].copy()
        comparison["forecast"] = forecast["forecast"].iloc[: len(actual)].to_numpy()
        comparison["naive"] = forecast["naive"].iloc[: len(actual)].to_numpy()
        comparison["timesfm_error"] = comparison["forecast"] - comparison["close"]
        comparison["naive_error"] = comparison["naive"] - comparison["close"]
        st.dataframe(comparison, use_container_width=True, hide_index=True)
    else:
        st.subheader("Forecast values")
        st.dataframe(forecast, use_container_width=True, hide_index=True)

    st.caption(
        "TimesFM is a general-purpose univariate time-series model. Stock prices are noisy, "
        "non-stationary, and influenced by events this app does not model."
    )

if __name__ == "__main__":
    main()
