"""
backtest.py
-----------
Causal mean-reversion backtest on the residual SARON_t = a + b * EURIBOR_t.

- Rolling alpha/beta at time t use only data <= t (via regressions.rolling_ols).
- Residual z-score at time t uses only past residuals.
- Trade decisions at t are executed at t+1 close (one-bar delay) to avoid
  signal-on-same-bar bias.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import regressions as reg


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series           # cumulative bps P&L over time
    positions: pd.Series        # -1, 0, +1
    rolling: pd.DataFrame       # alpha, beta, fitted, residual, residual_z
    stats: dict


def _safe_sharpe(daily_pnl: pd.Series) -> float:
    s = daily_pnl.dropna()
    if len(s) < 30 or s.std(ddof=0) == 0:
        return float("nan")
    return float(s.mean() / s.std(ddof=0) * np.sqrt(252))


def backtest_residual_meanrev(
    saron_level: pd.Series,
    euribor_level: pd.Series,
    rolling_beta_window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 3.0,
    max_hold_days: int = 30,
    tcost_bps: float = 0.5,
    bp_multiplier: float = 100.0,
    one_bar_delay: bool = True,
) -> BacktestResult:
    """Long SARON / short beta * EURIBOR when residual_z < -entry, opposite
    when residual_z > +entry. Exit on z within +/- exit_z or stop / max hold.
    P&L is reported in BPS using bp_multiplier (price-space * 100 = bps).
    """
    rol = reg.rolling_ols(saron_level, euribor_level, window=rolling_beta_window)
    df = pd.concat([saron_level, euribor_level, rol], axis=1).dropna()
    df.columns = ["s", "e", "alpha", "beta", "r2", "fitted", "residual", "residual_z"]
    if df.empty:
        return BacktestResult(pd.DataFrame(), pd.Series(dtype=float),
                              pd.Series(dtype=float), rol, {})

    # decision lag: position from yesterday's signal applies today
    sig_z = df["residual_z"].shift(1 if one_bar_delay else 0)
    sig_b = df["beta"].shift(1 if one_bar_delay else 0)

    positions = pd.Series(0.0, index=df.index)
    pos = 0; entry_idx = -1; entry_s = np.nan; entry_e = np.nan; entry_beta = np.nan
    trades_recs: list[dict] = []

    s_vals = df["s"].values; e_vals = df["e"].values
    z_vals = sig_z.values; b_vals = sig_b.values

    for i in range(len(df)):
        z = z_vals[i]; b = b_vals[i]
        if pos == 0:
            if not np.isnan(z) and not np.isnan(b):
                if z < -entry_z:
                    pos = +1; entry_idx = i
                    entry_s = s_vals[i]; entry_e = e_vals[i]; entry_beta = b
                elif z > entry_z:
                    pos = -1; entry_idx = i
                    entry_s = s_vals[i]; entry_e = e_vals[i]; entry_beta = b
        else:
            held = i - entry_idx
            stop_hit = (pos == -1 and not np.isnan(z) and z >=  stop_z) or \
                       (pos == +1 and not np.isnan(z) and z <= -stop_z)
            exit_hit = (not np.isnan(z) and abs(z) <= exit_z)
            time_hit = held >= max_hold_days
            if stop_hit or exit_hit or time_hit or i == len(df) - 1:
                pnl_s = pos * (s_vals[i] - entry_s) * bp_multiplier
                pnl_e = -pos * entry_beta * (e_vals[i] - entry_e) * bp_multiplier
                pnl   = pnl_s + pnl_e - tcost_bps   # tcost on round-trip
                trades_recs.append({
                    "entry_date": df.index[entry_idx], "exit_date": df.index[i],
                    "side": "LONG SARON" if pos == +1 else "SHORT SARON",
                    "entry_z": z_vals[entry_idx], "exit_z": z,
                    "entry_S": entry_s, "exit_S": s_vals[i],
                    "entry_E": entry_e, "exit_E": e_vals[i],
                    "hedge_beta": entry_beta,
                    "pnl_bps": pnl, "hold_days": held,
                    "reason": ("stop" if stop_hit else "exit" if exit_hit
                               else "time" if time_hit else "forced_close"),
                })
                pos = 0; entry_idx = -1; entry_s = np.nan; entry_e = np.nan; entry_beta = np.nan
        positions.iloc[i] = pos

    trades = pd.DataFrame(trades_recs)
    if trades.empty:
        equity = pd.Series(0.0, index=df.index)
    else:
        # equity = cumulative sum of pnls at exit dates, ffilled
        equity_at_exits = trades.set_index("exit_date")["pnl_bps"].cumsum()
        equity = equity_at_exits.reindex(df.index).ffill().fillna(0.0)

    daily_pnl = equity.diff().fillna(0.0)
    stats = {
        "n_trades": int(len(trades)),
        "win_rate": float((trades["pnl_bps"] > 0).mean()) if not trades.empty else float("nan"),
        "avg_win_bps": float(trades.loc[trades["pnl_bps"] > 0, "pnl_bps"].mean()) if not trades.empty else float("nan"),
        "avg_loss_bps": float(trades.loc[trades["pnl_bps"] < 0, "pnl_bps"].mean()) if not trades.empty else float("nan"),
        "total_pnl_bps": float(trades["pnl_bps"].sum()) if not trades.empty else 0.0,
        "max_dd_bps": float((equity - equity.cummax()).min()),
        "avg_hold_days": float(trades["hold_days"].mean()) if not trades.empty else float("nan"),
        "sharpe": _safe_sharpe(daily_pnl),
        "current_position": int(positions.iloc[-1]) if len(positions) else 0,
        "current_z": float(df["residual_z"].iloc[-1]) if not df.empty else float("nan"),
    }
    return BacktestResult(trades=trades, equity=equity, positions=positions,
                          rolling=rol, stats=stats)
