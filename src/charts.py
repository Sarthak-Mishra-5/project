"""
charts.py
---------
Plotly chart builders. Dark trading-desk theme, consistent across the app.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
THEME = dict(
    template="plotly_dark",
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
    font=dict(family="Inter, system-ui, sans-serif", size=12, color="#e6e6e6"),
)
POSITIVE_COLOR = "#15c39a"
NEGATIVE_COLOR = "#e85a4f"
NEUTRAL_COLOR  = "#7088ff"
ACCENT_COLOR   = "#f5b400"


def _apply(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        **THEME,
        height=height,
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=14, color="#f5f5f5")),
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="#262730", zerolinecolor="#3a3b46"),
        yaxis=dict(gridcolor="#262730", zerolinecolor="#3a3b46"),
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# Time-series overlay
# ---------------------------------------------------------------------------
def lines(df: pd.DataFrame, title: str, y_label: str = "", normalize: bool = False) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        return _apply(fig, title=title)
    plot_df = df.copy()
    if normalize:
        first = plot_df.apply(lambda s: s.dropna().iloc[0] if s.dropna().size else np.nan)
        plot_df = (plot_df - first) * 1.0
    for c in plot_df.columns:
        fig.add_trace(go.Scatter(
            x=plot_df.index, y=plot_df[c], mode="lines", name=str(c),
            line=dict(width=1.4),
        ))
    fig.update_yaxes(title=y_label)
    return _apply(fig, title=title, height=420)


def bar_changes(series: pd.Series, title: str) -> go.Figure:
    fig = go.Figure()
    if series is None or series.empty:
        return _apply(fig, title=title)
    colors = [POSITIVE_COLOR if v >= 0 else NEGATIVE_COLOR for v in series.values]
    fig.add_trace(go.Bar(x=series.index, y=series.values, marker_color=colors, name="daily Δ"))
    fig.update_yaxes(title="bps")
    return _apply(fig, title=title)


def zscore_chart(z: pd.DataFrame, title: str, bands: tuple = (-2, 2, -3, 3)) -> go.Figure:
    fig = go.Figure()
    if z.empty:
        return _apply(fig, title=title)
    for c in z.columns:
        fig.add_trace(go.Scatter(x=z.index, y=z[c], mode="lines", name=str(c), line=dict(width=1.3)))
    for b, col in zip(bands, ["#3a3b46", "#3a3b46", "#5c4040", "#5c4040"]):
        fig.add_hline(y=b, line=dict(color=col, width=1, dash="dot"))
    fig.update_yaxes(title="z-score")
    return _apply(fig, title=title, height=380)


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------
def heatmap(values: pd.DataFrame, title: str, colorscale: str = "RdBu",
            zmid: float = 0.0, fmt: str = ".2f") -> go.Figure:
    fig = go.Figure()
    if values.empty:
        return _apply(fig, title=title)
    z = values.astype(float).values
    fig.add_trace(go.Heatmap(
        z=z, x=[str(c) for c in values.columns], y=[str(i) for i in values.index],
        colorscale=colorscale, zmid=zmid,
        zmin=float(np.nanmin(z)) if np.isfinite(z).any() else None,
        zmax=float(np.nanmax(z)) if np.isfinite(z).any() else None,
        colorbar=dict(thickness=10),
        text=values.round(3).values, texttemplate=f"%{{text:{fmt}}}",
        hovertemplate="x=%{x}<br>y=%{y}<br>v=%{z:.3f}<extra></extra>",
    ))
    return _apply(fig, title=title, height=max(280, 22 * len(values.index) + 80))


def vector_heatmap(series: pd.Series, title: str, colorscale: str = "RdBu") -> go.Figure:
    """One-row heatmap of current z-scores or percentiles."""
    fig = go.Figure()
    if series.empty:
        return _apply(fig, title=title)
    vals = series.values.reshape(1, -1).astype(float)
    fig.add_trace(go.Heatmap(
        z=vals, x=[str(c) for c in series.index], y=["current"],
        colorscale=colorscale, zmid=0.0,
        text=series.round(2).values.reshape(1, -1), texttemplate="%{text}",
        colorbar=dict(thickness=10),
    ))
    return _apply(fig, title=title, height=180)


# ---------------------------------------------------------------------------
# Scatter regression
# ---------------------------------------------------------------------------
def regression_scatter(
    y: pd.Series, x: pd.Series, title: str,
    fitted: pd.Series | None = None,
    highlight_last: bool = True,
) -> go.Figure:
    fig = go.Figure()
    j = pd.concat([y, x], axis=1).dropna()
    if j.empty:
        return _apply(fig, title=title)
    j.columns = ["y", "x"]

    # Color points by time (oldest dark, newest bright)
    days_from_start = (j.index - j.index.min()).days
    colors = days_from_start / max(1, days_from_start.max())

    fig.add_trace(go.Scatter(
        x=j["x"], y=j["y"], mode="markers",
        marker=dict(size=5, color=colors, colorscale="Viridis", showscale=True,
                    colorbar=dict(thickness=8, title="time")),
        name="history",
        hovertemplate="date=%{customdata}<br>x=%{x:.3f}<br>y=%{y:.3f}<extra></extra>",
        customdata=[d.strftime("%Y-%m-%d") for d in j.index],
    ))

    # OLS line
    xs = np.linspace(j["x"].min(), j["x"].max(), 100)
    slope, intercept = np.polyfit(j["x"], j["y"], 1)
    fig.add_trace(go.Scatter(
        x=xs, y=intercept + slope * xs, mode="lines", name=f"OLS: y = {intercept:.2f} + {slope:.3f}·x",
        line=dict(color=ACCENT_COLOR, width=2, dash="dash"),
    ))

    if highlight_last and len(j) > 0:
        fig.add_trace(go.Scatter(
            x=[j["x"].iloc[-1]], y=[j["y"].iloc[-1]], mode="markers",
            marker=dict(size=12, color=ACCENT_COLOR, line=dict(color="white", width=2)),
            name="current",
        ))

    fig.update_xaxes(title=str(x.name))
    fig.update_yaxes(title=str(y.name))
    return _apply(fig, title=title, height=460)


# ---------------------------------------------------------------------------
# Rolling stats panel (beta + R² + residual + residual-z stacked)
# ---------------------------------------------------------------------------
def rolling_regression_panel(rolling: pd.DataFrame, title: str) -> go.Figure:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                        row_heights=[0.25, 0.20, 0.30, 0.25], vertical_spacing=0.03,
                        subplot_titles=("Rolling β", "Rolling R²", "Residual (bps)", "Residual z-score"))
    if rolling.empty:
        return _apply(fig, title=title, height=700)
    fig.add_trace(go.Scatter(x=rolling.index, y=rolling["beta"], line=dict(color=NEUTRAL_COLOR, width=1.4),
                             name="β"), 1, 1)
    fig.add_trace(go.Scatter(x=rolling.index, y=rolling["r2"],  line=dict(color=ACCENT_COLOR, width=1.4),
                             name="R²"), 2, 1)
    fig.add_trace(go.Scatter(x=rolling.index, y=rolling["residual"], line=dict(color="#e2e2e2", width=1.2),
                             name="residual"), 3, 1)
    fig.add_trace(go.Scatter(x=rolling.index, y=rolling["residual_z"],
                             line=dict(color=POSITIVE_COLOR, width=1.2), name="resid z"), 4, 1)
    for b in (-2, 2):
        fig.add_hline(y=b, row=4, col=1, line=dict(color="#5c4040", dash="dot", width=1))
    fig.add_hline(y=0, row=3, col=1, line=dict(color="#3a3b46", dash="dot", width=1))
    fig.update_layout(**THEME, height=700, showlegend=False,
                      margin=dict(l=40, r=20, t=70, b=40),
                      title=dict(text=title, x=0.01))
    for r in range(1, 5):
        fig.update_xaxes(gridcolor="#262730", row=r, col=1)
        fig.update_yaxes(gridcolor="#262730", row=r, col=1)
    return fig


# ---------------------------------------------------------------------------
# Backtest equity + trade arrows
# ---------------------------------------------------------------------------
def backtest_chart(equity: pd.Series, trades: pd.DataFrame, level: pd.Series | None = None,
                   title: str = "Backtest equity") -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.55, 0.45], vertical_spacing=0.06,
                        subplot_titles=("Cumulative P&L (bps)", "SARON instrument level (bps)"))
    if equity is not None and not equity.empty:
        fig.add_trace(go.Scatter(x=equity.index, y=equity.values, fill="tozeroy",
                                 line=dict(color=POSITIVE_COLOR, width=1.4), name="cum P&L"), 1, 1)
    if level is not None and not level.empty:
        fig.add_trace(go.Scatter(x=level.index, y=level.values, line=dict(color="#e2e2e2", width=1.2),
                                 name=str(level.name)), 2, 1)
        if trades is not None and not trades.empty:
            longs  = trades[trades["side"] == "LONG SARON"]
            shorts = trades[trades["side"] == "SHORT SARON"]
            if not longs.empty:
                fig.add_trace(go.Scatter(x=longs["entry_date"], y=longs["entry_S"], mode="markers",
                                         marker=dict(symbol="triangle-up", color=POSITIVE_COLOR, size=10),
                                         name="LONG entry"), 2, 1)
            if not shorts.empty:
                fig.add_trace(go.Scatter(x=shorts["entry_date"], y=shorts["entry_S"], mode="markers",
                                         marker=dict(symbol="triangle-down", color=NEGATIVE_COLOR, size=10),
                                         name="SHORT entry"), 2, 1)
            fig.add_trace(go.Scatter(x=trades["exit_date"], y=trades["exit_S"], mode="markers",
                                     marker=dict(symbol="x", color="#aaaaaa", size=8), name="exit"), 2, 1)
    fig.update_layout(**THEME, height=620,
                      title=dict(text=title, x=0.01), margin=dict(l=40, r=20, t=70, b=40),
                      legend=dict(orientation="h", y=1.04, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"))
    for r in (1, 2):
        fig.update_xaxes(gridcolor="#262730", row=r, col=1)
        fig.update_yaxes(gridcolor="#262730", row=r, col=1)
    return fig
