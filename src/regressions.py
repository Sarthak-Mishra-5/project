"""
regressions.py
--------------
OLS, rolling beta, rolling R-squared, residual z-scores, multi-factor models.
Causal: rolling parameters at time t use only observations <= t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


# ---------------------------------------------------------------------------
# Static OLS
# ---------------------------------------------------------------------------
@dataclass
class StaticOLS:
    alpha: float
    beta: float
    r2: float
    nobs: int
    t_alpha: float
    t_beta: float
    p_alpha: float
    p_beta: float
    residuals: pd.Series
    fitted: pd.Series

    def summary_row(self) -> dict:
        return {
            "alpha": self.alpha, "beta": self.beta, "R2": self.r2, "n": self.nobs,
            "t_alpha": self.t_alpha, "t_beta": self.t_beta,
            "p_alpha": self.p_alpha, "p_beta": self.p_beta,
        }


def static_ols(y: pd.Series, x: pd.Series, robust: bool = False) -> StaticOLS | None:
    df = pd.concat([y, x], axis=1).dropna()
    df.columns = ["y", "x"]
    if len(df) < 15:
        return None
    X = sm.add_constant(df["x"])
    cov = "HC1" if robust else "nonrobust"
    res = sm.OLS(df["y"], X).fit(cov_type=cov)
    fitted = pd.Series(res.fittedvalues, index=df.index, name="fitted")
    resid  = pd.Series(res.resid,        index=df.index, name="residual")
    return StaticOLS(
        alpha=float(res.params["const"]),
        beta=float(res.params["x"]),
        r2=float(res.rsquared),
        nobs=int(res.nobs),
        t_alpha=float(res.tvalues["const"]),
        t_beta=float(res.tvalues["x"]),
        p_alpha=float(res.pvalues["const"]),
        p_beta=float(res.pvalues["x"]),
        residuals=resid, fitted=fitted,
    )


# ---------------------------------------------------------------------------
# Rolling OLS (causal). Each row at time t uses data t-w+1 .. t.
# ---------------------------------------------------------------------------
def rolling_ols(
    y: pd.Series,
    x: pd.Series,
    window: int = 60,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Returns columns: alpha, beta, r2, fitted, residual, residual_z.
    The residual_z uses a rolling mean/std of residuals computed with the
    same window for an apples-to-apples signal.
    """
    j = pd.concat([y, x], axis=1).dropna()
    j.columns = ["y", "x"]
    mp = min_periods or max(20, window // 2)

    alpha = pd.Series(index=j.index, dtype=float)
    beta  = pd.Series(index=j.index, dtype=float)
    r2    = pd.Series(index=j.index, dtype=float)
    fitted = pd.Series(index=j.index, dtype=float)

    # Closed-form OLS on rolling slices -- fast and lookahead-free.
    yarr = j["y"].to_numpy(dtype=float)
    xarr = j["x"].to_numpy(dtype=float)

    for i in range(len(j)):
        lo = max(0, i - window + 1)
        if i - lo + 1 < mp:
            continue
        ys = yarr[lo : i + 1]; xs = xarr[lo : i + 1]
        xm = xs.mean(); ym = ys.mean()
        sxx = ((xs - xm) ** 2).sum()
        if sxx <= 0:
            continue
        b = ((xs - xm) * (ys - ym)).sum() / sxx
        a = ym - b * xm
        alpha.iloc[i] = a; beta.iloc[i] = b
        yhat = a + b * xs
        ss_res = ((ys - yhat) ** 2).sum()
        ss_tot = ((ys - ym) ** 2).sum()
        r2.iloc[i] = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        fitted.iloc[i] = a + b * xs[-1]

    residual = j["y"] - fitted
    # rolling z-score of the residual using same window
    mu = residual.rolling(window, min_periods=mp).mean()
    sd = residual.rolling(window, min_periods=mp).std(ddof=0)
    resid_z = (residual - mu) / sd.replace(0, np.nan)

    return pd.DataFrame({
        "alpha": alpha, "beta": beta, "r2": r2,
        "fitted": fitted, "residual": residual, "residual_z": resid_z,
    })


# ---------------------------------------------------------------------------
# Multi-factor static OLS
# ---------------------------------------------------------------------------
@dataclass
class MultiOLS:
    params: pd.Series
    tvalues: pd.Series
    pvalues: pd.Series
    r2: float
    r2_adj: float
    nobs: int
    residuals: pd.Series
    fitted: pd.Series
    overfit_warning: str | None


def multi_ols(y: pd.Series, X: pd.DataFrame, robust: bool = False,
              warn_ratio: float = 10.0) -> MultiOLS | None:
    df = pd.concat([y.rename("__y__"), X], axis=1).dropna()
    if len(df) < max(20, X.shape[1] * 5):
        return None
    Y = df["__y__"]
    XX = sm.add_constant(df.drop(columns="__y__"))
    cov = "HC1" if robust else "nonrobust"
    res = sm.OLS(Y, XX).fit(cov_type=cov)

    warn = None
    obs_per_var = len(df) / max(1, XX.shape[1])
    if obs_per_var < warn_ratio:
        warn = (
            f"Only {obs_per_var:.1f} observations per variable "
            f"({int(res.nobs)} obs / {XX.shape[1]} vars). Risk of overfitting."
        )
    return MultiOLS(
        params=res.params, tvalues=res.tvalues, pvalues=res.pvalues,
        r2=float(res.rsquared), r2_adj=float(res.rsquared_adj), nobs=int(res.nobs),
        residuals=pd.Series(res.resid, index=df.index),
        fitted=pd.Series(res.fittedvalues, index=df.index),
        overfit_warning=warn,
    )
