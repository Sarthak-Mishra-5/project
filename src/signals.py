"""
signals.py
----------
Generates SARON trade candidates from regression residuals, standalone
z-scores, EURIBOR impulse, and fly consistency. Confidence score is a
transparent weighted combination of components.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np
import pandas as pd

from . import regressions as reg
from . import analytics as an


# ---------------------------------------------------------------------------
# Candidate row schema
# ---------------------------------------------------------------------------
TRADE_COLUMNS = [
    "saron_instrument", "trade_type", "current_level", "historical_mean",
    "z_score", "percentile_1y", "percentile_2y",
    "euribor_proxy", "beta", "fitted", "residual", "residual_z",
    "rolling_corr", "rolling_beta_std", "lead_lag_corr_best", "lead_lag_best_k",
    "suggested_direction", "entry_level", "target_level", "stop_level",
    "hit_ratio", "max_dd", "avg_hold_days", "n_trades",
    "confidence", "rationale", "risks",
]


def _empty_row() -> dict:
    return {c: np.nan for c in TRADE_COLUMNS}


# ---------------------------------------------------------------------------
# Score builders (each returns 0..1)
# ---------------------------------------------------------------------------
def _score_abs_z(z: float, sat: float = 4.0) -> float:
    if pd.isna(z): return 0.0
    return float(min(abs(z) / sat, 1.0))


def _score_corr(c: float) -> float:
    if pd.isna(c): return 0.0
    return float(min(abs(c), 1.0))


def _score_beta_stability(beta_series: pd.Series) -> float:
    """High = low coefficient-of-variation of recent rolling beta."""
    s = beta_series.dropna().iloc[-60:]
    if len(s) < 10 or abs(s.mean()) < 1e-9:
        return 0.0
    cv = s.std() / abs(s.mean())
    return float(max(0.0, 1.0 - min(cv, 1.0)))


def _score_leadlag(corr: float, k: int) -> float:
    """Strong positive corr at positive lag (EURIBOR leads) = good catch-up signal."""
    if pd.isna(corr) or pd.isna(k): return 0.0
    base = min(abs(corr), 1.0)
    if k > 0:    bonus = 1.0
    elif k == 0: bonus = 0.5
    else:        bonus = 0.2
    return float(base * bonus)


def _score_hit_rate(hr: float) -> float:
    if pd.isna(hr): return 0.0
    # remap 0.4..0.7 -> 0..1
    return float(np.clip((hr - 0.4) / 0.3, 0.0, 1.0))


def _score_pctile(p1y: float, p2y: float) -> float:
    """Reward extremity (close to 0 or 1)."""
    vals = [v for v in (p1y, p2y) if not pd.isna(v)]
    if not vals: return 0.0
    extremity = max(abs(0.5 - v) * 2 for v in vals)
    return float(min(extremity, 1.0))


# ---------------------------------------------------------------------------
# Tiny embedded mean-reversion backtest used only to populate hit-rate / DD
# in the scanner. Full backtest UI lives in backtest.py.
# ---------------------------------------------------------------------------
def _quick_resid_backtest(
    residual: pd.Series, resid_z: pd.Series,
    entry_z: float = 2.0, exit_z: float = 0.5, stop_z: float = 3.0,
    max_hold: int = 30, tcost_bps: float = 0.0,
) -> dict:
    """Vectorised-ish state machine on the residual."""
    out = {"n_trades": 0, "hit_ratio": np.nan, "max_dd": np.nan, "avg_hold": np.nan}
    df = pd.concat([residual, resid_z], axis=1).dropna()
    df.columns = ["r", "z"]
    if len(df) < 60:
        return out

    pos = 0; entry_r = np.nan; entry_i = -1
    trades = []
    for i, (z, r) in enumerate(zip(df["z"].values, df["r"].values)):
        if pos == 0:
            if z > entry_z:    pos, entry_r, entry_i = -1, r, i
            elif z < -entry_z: pos, entry_r, entry_i = +1, r, i
        else:
            held = i - entry_i
            stop_hit = (pos == -1 and z >= stop_z) or (pos == +1 and z <= -stop_z)
            exit_hit = abs(z) <= exit_z
            if stop_hit or exit_hit or held >= max_hold:
                pnl = pos * (r - entry_r) - tcost_bps * 1e-4
                trades.append({"pnl": pnl, "hold": held})
                pos = 0; entry_r = np.nan; entry_i = -1

    if not trades:
        return out
    pnls = np.array([t["pnl"] for t in trades])
    cum  = np.cumsum(pnls)
    dd   = cum - np.maximum.accumulate(cum)
    out["n_trades"]   = int(len(trades))
    out["hit_ratio"]  = float((pnls > 0).mean())
    out["max_dd"]     = float(dd.min()) if len(dd) else np.nan
    out["avg_hold"]   = float(np.mean([t["hold"] for t in trades]))
    return out


# ---------------------------------------------------------------------------
# Per-pair candidate evaluator
# ---------------------------------------------------------------------------
def _evaluate_pair(
    s_levels: pd.Series, e_levels: pd.Series,
    s_chg: pd.Series, e_chg: pd.Series,
    weights: dict, thresholds: dict,
    rolling_window: int = 60, leadlag_max: int = 10,
) -> dict | None:
    """Returns a candidate row dict, or None if data insufficient."""
    if len(s_levels.dropna()) < 80 or len(e_levels.dropna()) < 80:
        return None

    # Rolling regression on levels (causal)
    rol = reg.rolling_ols(s_levels, e_levels, window=rolling_window)
    if rol["beta"].dropna().empty:
        return None
    last = rol.iloc[-1]
    resid = rol["residual"]; resid_z = rol["residual_z"]

    # Standalone z-score / percentiles on the SARON instrument itself
    z_self_series = an.rolling_zscore(s_levels.to_frame("s"), window=rolling_window)["s"]
    pct_1y = an.rolling_percentile(s_levels.to_frame("s"), 252)["s"].iloc[-1]
    pct_2y = an.rolling_percentile(s_levels.to_frame("s"), 504)["s"].iloc[-1]

    # Rolling correlation (level)
    rcorr = an.rolling_correlation(s_levels, e_levels, rolling_window)
    rcorr_now = float(rcorr.iloc[-1]) if not rcorr.empty else np.nan

    # Lead-lag on changes
    ll = an.lead_lag_corr(s_chg, e_chg, leadlag_max)
    if ll.dropna().empty:
        ll_best_k, ll_best_c = np.nan, np.nan
    else:
        ll_best_k = int(ll.abs().idxmax())
        ll_best_c = float(ll.loc[ll_best_k])

    # Quick backtest on the residual
    bt = _quick_resid_backtest(
        resid, resid_z,
        entry_z=thresholds.get("entry_z", 2.0),
        exit_z=thresholds.get("exit_z", 0.5),
        stop_z=thresholds.get("stop_z", 3.0),
    )

    # Direction / levels
    rz = float(last["residual_z"]) if not pd.isna(last["residual_z"]) else np.nan
    direction = "FLAT"
    if not pd.isna(rz):
        if rz >  thresholds.get("entry_z", 2.0): direction = "SHORT SARON (rich vs EURIBOR)"
        elif rz < -thresholds.get("entry_z", 2.0): direction = "LONG SARON (cheap vs EURIBOR)"

    current = float(s_levels.iloc[-1])
    fitted  = float(last["fitted"]) if not pd.isna(last["fitted"]) else np.nan
    sd_resid = float(resid.dropna().iloc[-rolling_window:].std(ddof=0)) if resid.dropna().size else np.nan

    entry_level = current
    target_level = fitted if not pd.isna(fitted) else np.nan
    if not pd.isna(sd_resid):
        stop_level = (current + sd_resid * thresholds.get("stop_z", 3.0) * (1 if direction.startswith("LONG") else -1)
                      if direction != "FLAT" else np.nan)
    else:
        stop_level = np.nan

    # Confidence score
    parts = {
        "abs_residual_z":         _score_abs_z(rz),
        "rolling_correlation":    _score_corr(rcorr_now),
        "rolling_beta_stability": _score_beta_stability(rol["beta"]),
        "lead_lag_confirmation":  _score_leadlag(ll_best_c, ll_best_k if not pd.isna(ll_best_k) else 0),
        "backtest_hit_rate":      _score_hit_rate(bt["hit_ratio"]),
        "percentile_extremity":   _score_pctile(pct_1y, pct_2y),
    }
    score = 0.0
    for k, w in weights.items():
        score += w * parts.get(k, 0.0)
    score = float(np.clip(score, 0.0, 1.0)) * 100.0

    # Rationale
    rationale_bits = []
    if abs(rz) >= thresholds.get("entry_z", 2.0):
        rationale_bits.append(f"residual z = {rz:+.2f} (dislocated vs EURIBOR proxy)")
    if not pd.isna(rcorr_now) and abs(rcorr_now) > 0.6:
        rationale_bits.append(f"rolling correlation = {rcorr_now:+.2f}")
    if not pd.isna(ll_best_k) and ll_best_k > 0 and abs(ll_best_c) > 0.3:
        rationale_bits.append(f"EURIBOR leads SARON by {ll_best_k} bd (r={ll_best_c:+.2f})")
    if not pd.isna(pct_1y) and (pct_1y > 0.9 or pct_1y < 0.1):
        rationale_bits.append(f"1y percentile = {pct_1y:.0%}")
    rationale = "; ".join(rationale_bits) if rationale_bits else "below trigger thresholds"

    risks = []
    if not pd.isna(rcorr_now) and abs(rcorr_now) < 0.3:
        risks.append("low rolling correlation -- relationship may be unstable")
    if _score_beta_stability(rol["beta"]) < 0.3:
        risks.append("unstable rolling beta")
    if not pd.isna(ll_best_k) and ll_best_k <= 0:
        risks.append("EURIBOR is NOT leading -- catch-up thesis weaker")
    if bt["n_trades"] is not None and (bt["n_trades"] or 0) < 5:
        risks.append("very few historical analogues")
    risks = "; ".join(risks) if risks else "standard event risk (SNB / ECB)"

    row = _empty_row()
    row.update({
        "saron_instrument": s_levels.name,
        "trade_type": "Mean-reversion (SARON vs EURIBOR residual)",
        "current_level": current,
        "historical_mean": float(s_levels.dropna().mean()),
        "z_score": float(z_self_series.iloc[-1]) if not pd.isna(z_self_series.iloc[-1]) else np.nan,
        "percentile_1y": pct_1y,
        "percentile_2y": pct_2y,
        "euribor_proxy": e_levels.name,
        "beta": float(last["beta"]) if not pd.isna(last["beta"]) else np.nan,
        "fitted": fitted,
        "residual": float(last["residual"]) if not pd.isna(last["residual"]) else np.nan,
        "residual_z": rz,
        "rolling_corr": rcorr_now,
        "rolling_beta_std": float(rol["beta"].dropna().iloc[-rolling_window:].std(ddof=0))
                            if rol["beta"].dropna().size else np.nan,
        "lead_lag_corr_best": ll_best_c, "lead_lag_best_k": ll_best_k,
        "suggested_direction": direction,
        "entry_level": entry_level, "target_level": target_level, "stop_level": stop_level,
        "hit_ratio": bt["hit_ratio"], "max_dd": bt["max_dd"],
        "avg_hold_days": bt["avg_hold"], "n_trades": bt["n_trades"],
        "confidence": score, "rationale": rationale, "risks": risks,
    })
    return row


# ---------------------------------------------------------------------------
# Public scanner
# ---------------------------------------------------------------------------
def scan_residual_signals(
    saron_levels: pd.DataFrame,
    euribor_levels: pd.DataFrame,
    weights: dict,
    thresholds: dict,
    rolling_window: int = 60,
    pair_strategy: str = "best",   # "best" | "same_index" | "all"
    leadlag_max: int = 10,
) -> pd.DataFrame:
    """Build a scanner table by pairing each SARON instrument with EURIBOR
    proxies. "best" picks the single EURIBOR column with highest level
    correlation per SARON instrument.
    """
    if saron_levels.empty or euribor_levels.empty:
        return pd.DataFrame(columns=TRADE_COLUMNS)

    s_chg = an.changes(saron_levels)
    e_chg = an.changes(euribor_levels)

    rows: list[dict] = []
    for sc in saron_levels.columns:
        s_l = saron_levels[sc]
        s_c = s_chg[sc]

        if pair_strategy == "best":
            # find euribor col with strongest |level corr| over full history
            j = pd.concat([s_l, euribor_levels], axis=1).dropna(how="any")
            if j.shape[0] < 50 or j.shape[1] < 2:
                continue
            corrs = j.corr().iloc[0, 1:].abs()
            best = corrs.idxmax()
            r = _evaluate_pair(s_l, euribor_levels[best],
                               s_c, e_chg[best],
                               weights, thresholds, rolling_window, leadlag_max)
            if r: rows.append(r)
        elif pair_strategy == "same_index":
            # match by trailing integer in the column name (3MS_5 <-> 3MS_5)
            m = ''.join([d for d in str(sc) if d.isdigit()])
            cand = [c for c in euribor_levels.columns if ''.join([d for d in str(c) if d.isdigit()]) == m]
            if not cand: continue
            for ec in cand:
                r = _evaluate_pair(s_l, euribor_levels[ec], s_c, e_chg[ec],
                                   weights, thresholds, rolling_window, leadlag_max)
                if r: rows.append(r)
        else:  # "all"
            for ec in euribor_levels.columns:
                r = _evaluate_pair(s_l, euribor_levels[ec], s_c, e_chg[ec],
                                   weights, thresholds, rolling_window, leadlag_max)
                if r: rows.append(r)

    out = pd.DataFrame(rows, columns=TRADE_COLUMNS) if rows else pd.DataFrame(columns=TRADE_COLUMNS)
    return out.sort_values("confidence", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Impulse signal (EURIBOR move not yet matched by SARON)
# ---------------------------------------------------------------------------
def euribor_impulse(
    saron_levels: pd.DataFrame, euribor_levels: pd.DataFrame,
    window_d: int = 3, min_bps: float = 5.0, bp_mult: float = 100.0,
    rolling_beta_window: int = 60, pair: str = "best",
) -> pd.DataFrame:
    """Flag EURIBOR-led catch-up setups.

    For each SARON instrument: pick best EURIBOR proxy, compute current
    rolling beta, then compare actual SARON move over `window_d` to the
    beta-implied SARON move from the EURIBOR move.

    catch_up_bps = (beta * euribor_move_bps) - saron_move_bps
    """
    if saron_levels.empty or euribor_levels.empty:
        return pd.DataFrame()
    rows = []
    for sc in saron_levels.columns:
        s_l = saron_levels[sc]
        j = pd.concat([s_l, euribor_levels], axis=1).dropna(how="any")
        if j.shape[0] < 50 or j.shape[1] < 2: continue
        corrs = j.corr().iloc[0, 1:].abs()
        best = corrs.idxmax()
        e_l = euribor_levels[best]

        rol = reg.rolling_ols(s_l, e_l, window=rolling_beta_window)
        beta_now = rol["beta"].iloc[-1] if not rol["beta"].empty else np.nan
        if pd.isna(beta_now): continue
        if len(s_l) <= window_d: continue
        s_move = (s_l.iloc[-1] - s_l.iloc[-1 - window_d]) * bp_mult
        e_move = (e_l.iloc[-1] - e_l.iloc[-1 - window_d]) * bp_mult
        if abs(e_move) < min_bps: continue
        implied = beta_now * e_move
        catch_up = implied - s_move
        rows.append({
            "saron_instrument": sc, "euribor_proxy": best,
            f"euribor_move_{window_d}d_bps": e_move,
            f"saron_move_{window_d}d_bps": s_move,
            "beta": beta_now, "implied_saron_bps": implied,
            "catch_up_bps": catch_up,
            "signal": "SARON should catch UP" if catch_up > 0 else "SARON should catch DOWN",
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("catch_up_bps", key=abs, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Fly consistency: compare SARON fly vs adjacent SARON spreads
# A fly is approximately spread_i minus spread_{i+1}. So fly_i - (spread_i -
# spread_{i+1}) should be near zero in price space (it IS exactly zero
# algebraically), so we instead flag fly residual versus a recent regression
# on the spread differential. This catches structural breaks.
# ---------------------------------------------------------------------------
def fly_consistency(
    fly_levels: pd.DataFrame, spread_levels: pd.DataFrame,
    rolling_window: int = 60,
) -> pd.DataFrame:
    rows = []
    for fc in fly_levels.columns:
        i_str = ''.join([d for d in str(fc) if d.isdigit()])
        if not i_str: continue
        i = int(i_str)
        s_left  = f"3MS_{i}";   s_right = f"3MS_{i+1}"
        if s_left not in spread_levels.columns or s_right not in spread_levels.columns:
            continue
        proxy = spread_levels[s_left] - spread_levels[s_right]
        proxy.name = f"{s_left} - {s_right}"
        rol = reg.rolling_ols(fly_levels[fc], proxy, window=rolling_window)
        if rol["residual_z"].dropna().empty: continue
        rz = float(rol["residual_z"].iloc[-1])
        rows.append({
            "fly_instrument": fc, "spread_proxy": proxy.name,
            "current_residual": float(rol["residual"].iloc[-1]),
            "residual_z": rz,
            "signal": ("FLY rich vs adjacent spreads" if rz > 1.5
                       else "FLY cheap vs adjacent spreads" if rz < -1.5
                       else "in line"),
        })
    if not rows:
        return pd.DataFrame(columns=["fly_instrument","spread_proxy","current_residual","residual_z","signal"])
    return pd.DataFrame(rows).sort_values("residual_z", key=abs, ascending=False).reset_index(drop=True)
