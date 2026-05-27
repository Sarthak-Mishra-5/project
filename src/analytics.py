"""
analytics.py
------------
Causal statistical primitives: rolling z-scores, percentiles, change tables,
heatmap-ready summaries. Nothing in this module looks ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Daily / weekly / monthly changes
# ---------------------------------------------------------------------------
def changes(df: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    return df.astype(float).diff(periods)


# ---------------------------------------------------------------------------
# Rolling z-score and percentile -- both are causal (no center, no future).
# ---------------------------------------------------------------------------
def rolling_zscore(df: pd.DataFrame, window: int = 60, min_periods: int | None = None) -> pd.DataFrame:
    """z_t = (x_t - mean_{t-w..t}) / std_{t-w..t}"""
    mp = min_periods or max(10, window // 3)
    mu  = df.rolling(window, min_periods=mp).mean()
    sig = df.rolling(window, min_periods=mp).std(ddof=0)
    return (df - mu) / sig.replace(0, np.nan)


def rolling_percentile(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """For each column, what percentile is the latest value within the
    trailing window? Causal (uses only past + current observation).
    """
    def _last_pct(x: np.ndarray) -> float:
        x = x[~np.isnan(x)]
        if x.size < 2:
            return np.nan
        last = x[-1]
        return float((x <= last).mean())
    mp = max(10, window // 3)
    return df.rolling(window, min_periods=mp).apply(_last_pct, raw=True)


# ---------------------------------------------------------------------------
# Summary table -- last value, recent moves, percentile snapshots
# ---------------------------------------------------------------------------
def summary_table(
    levels: pd.DataFrame,
    lookbacks_d: dict[str, int] | None = None,
    pct_windows_d: dict[str, int] | None = None,
    z_window: int = 60,
) -> pd.DataFrame:
    """Per-column dashboard line for current state.

    Returns columns:
      Last, Chg_1d, Chg_1w, Chg_1m, Z_<w>d,
      Pct_3m, Pct_6m, Pct_1y, Pct_2y
    """
    lookbacks_d  = lookbacks_d  or {"Chg_1d": 1, "Chg_1w": 5, "Chg_1m": 21}
    pct_windows_d = pct_windows_d or {"Pct_3m": 63, "Pct_6m": 126, "Pct_1y": 252, "Pct_2y": 504}

    if levels.empty:
        return pd.DataFrame()

    out = pd.DataFrame(index=levels.columns)
    out["Last"] = levels.iloc[-1].values

    for label, n in lookbacks_d.items():
        if len(levels) > n:
            out[label] = (levels.iloc[-1] - levels.iloc[-1 - n]).values
        else:
            out[label] = np.nan

    z = rolling_zscore(levels, window=z_window).iloc[-1]
    out[f"Z_{z_window}d"] = z.values

    for label, w in pct_windows_d.items():
        out[label] = rolling_percentile(levels, w).iloc[-1].values

    return out.astype(float)


# ---------------------------------------------------------------------------
# Correlation matrices
# ---------------------------------------------------------------------------
def cross_correlation_matrix(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Pearson corr of every column in `a` against every column in `b`,
    on the inner-joined index. NaNs are pairwise-dropped per cell.
    """
    if a.empty or b.empty:
        return pd.DataFrame()
    idx = a.index.intersection(b.index)
    a = a.loc[idx]; b = b.loc[idx]
    out = pd.DataFrame(index=a.columns, columns=b.columns, dtype=float)
    for ca in a.columns:
        ax = a[ca]
        for cb in b.columns:
            bx = b[cb]
            joint = pd.concat([ax, bx], axis=1).dropna()
            if len(joint) < 10:
                out.loc[ca, cb] = np.nan
            else:
                out.loc[ca, cb] = joint.iloc[:, 0].corr(joint.iloc[:, 1])
    return out.astype(float)


def rolling_correlation(a: pd.Series, b: pd.Series, window: int) -> pd.Series:
    j = pd.concat([a, b], axis=1).dropna()
    if len(j) < window:
        return pd.Series(index=j.index, dtype=float)
    return j.iloc[:, 0].rolling(window).corr(j.iloc[:, 1])


# ---------------------------------------------------------------------------
# Lead-lag correlation. lag>0 means EURIBOR leads (we lag euribor positively
# and correlate with same-date SARON change).
# ---------------------------------------------------------------------------
def lead_lag_corr(
    saron_changes: pd.Series,
    euribor_changes: pd.Series,
    max_lag: int = 10,
) -> pd.Series:
    """Returns Pearson corr at each lag k in [-max_lag, +max_lag]
    where corr(k) = corr( SARON_t , EURIBOR_{t-k} ).
    k>0  -> EURIBOR leads SARON
    k<0  -> SARON  leads EURIBOR
    """
    out = {}
    j = pd.concat([saron_changes, euribor_changes], axis=1).dropna()
    if len(j) < 30:
        return pd.Series(dtype=float)
    s = j.iloc[:, 0]; e = j.iloc[:, 1]
    for k in range(-max_lag, max_lag + 1):
        eshift = e.shift(k)
        d = pd.concat([s, eshift], axis=1).dropna()
        if len(d) < 20:
            out[k] = np.nan
            continue
        out[k] = d.iloc[:, 0].corr(d.iloc[:, 1])
    return pd.Series(out, name="lead_lag_corr")


def lead_lag_matrix(
    saron_changes: pd.DataFrame,
    euribor_changes: pd.DataFrame,
    max_lag: int = 10,
) -> dict[str, pd.DataFrame]:
    """For each SARON column, build a (lags x euribor_cols) heatmap matrix.
    Returns dict[saron_col -> DataFrame indexed by lag].
    """
    out: dict[str, pd.DataFrame] = {}
    for sc in saron_changes.columns:
        mat = pd.DataFrame(
            index=list(range(-max_lag, max_lag + 1)),
            columns=euribor_changes.columns, dtype=float,
        )
        for ec in euribor_changes.columns:
            mat[ec] = lead_lag_corr(saron_changes[sc], euribor_changes[ec], max_lag)
        out[sc] = mat
    return out
