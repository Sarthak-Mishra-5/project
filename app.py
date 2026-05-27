"""
SARON ↔ EURIBOR 3-Month Spread/Fly Dashboard
============================================
Run with:
    streamlit run app.py
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader   import load_config, load_all
from src.data_cleaning import align, split_classified, derive_spreads, derive_flies, to_bps
from src.analytics     import (changes, rolling_zscore, rolling_percentile, summary_table,
                               cross_correlation_matrix, rolling_correlation, lead_lag_matrix)
from src.regressions   import static_ols, rolling_ols, multi_ols
from src.signals       import scan_residual_signals, euribor_impulse, fly_consistency, TRADE_COLUMNS
from src.backtest      import backtest_residual_meanrev
from src.charts        import (lines, bar_changes, zscore_chart, heatmap, vector_heatmap,
                               regression_scatter, rolling_regression_panel, backtest_chart)


# =============================================================================
# Page config & light CSS polish
# =============================================================================
st.set_page_config(page_title="SARON / EURIBOR RV Dashboard", layout="wide",
                   initial_sidebar_state="expanded", page_icon="📈")

st.markdown("""
<style>
  .block-container {padding-top: 1.2rem; padding-bottom: 1.5rem;}
  div[data-testid="stMetric"] {background:#161821; padding:.6rem .8rem; border-radius:6px;
                               border:1px solid #262a36;}
  div[data-testid="stMetricLabel"] p {color:#9aa0aa; font-size:.78rem;}
  .stTabs [data-baseweb="tab-list"] {gap: 2px;}
  .stTabs [data-baseweb="tab"] {background:#161821; padding:8px 16px; border-radius:6px 6px 0 0;}
  .stTabs [aria-selected="true"] {background:#262a36;}
  .sig-badge {display:inline-block; padding:2px 8px; border-radius:4px; font-size:.75rem;
              font-weight:600; margin-right:4px;}
  .sig-long  {background:#103d2e; color:#15c39a;}
  .sig-short {background:#3d1414; color:#e85a4f;}
  .sig-flat  {background:#2a2d38; color:#9aa0aa;}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Cached loaders
# =============================================================================
@st.cache_data(show_spinner=False)
def _cached_load(config_path: str):
    cfg = load_config(config_path)
    frames, reports = load_all(cfg)
    return cfg, frames, reports


@st.cache_data(show_spinner=False)
def _cached_align(_frames_key: str, frames: dict, how: str, ffill: bool):
    return align(frames, how=how, ffill_levels=ffill)


def _frames_signature(frames: dict) -> str:
    return "|".join(f"{k}:{df.shape[0]}x{df.shape[1]}" for k, df in frames.items())


# =============================================================================
# Load
# =============================================================================
try:
    cfg, frames, reports = _cached_load("config.yaml")
except Exception as e:
    st.error(f"Failed to load config or data: {e}")
    st.stop()


# =============================================================================
# Sidebar -- global controls
# =============================================================================
st.sidebar.title("⚙️  Controls")

with st.sidebar.expander("📂 Data sources", expanded=False):
    for k, r in reports.items():
        st.write(f"**{k}**")
        st.caption(f"`{r.path}`")
        st.caption(f"rows={r.rows}, dates {r.date_min.date() if r.date_min is not None else '—'} → "
                   f"{r.date_max.date() if r.date_max is not None else '—'}")
        if r.warnings:
            st.warning(f"{len(r.warnings)} warning(s) — see Data Overview tab")

st.sidebar.subheader("Alignment")
join_mode = st.sidebar.radio("Join mode", ["inner", "left", "ffill"],
                             index=["inner","left","ffill"].index(cfg["analytics"].get("join_mode","inner")),
                             horizontal=True)
ffill_levels = st.sidebar.checkbox("Forward-fill levels (only used in ffill mode)",
                                   value=bool(cfg["analytics"].get("fwd_fill_levels", False)))

aligned = _cached_align(_frames_signature(frames), frames, join_mode, ffill_levels)

# Date filter
if aligned.empty:
    st.error("Aligned dataset is empty. Check file presence and join mode.")
    st.stop()

min_d, max_d = aligned.index.min().date(), aligned.index.max().date()
st.sidebar.subheader("Date range")
date_from, date_to = st.sidebar.date_input("Window", value=(min_d, max_d),
                                           min_value=min_d, max_value=max_d)
aligned_f = aligned.loc[str(date_from):str(date_to)]

# Bps multiplier
bp_mult = float(cfg["analytics"].get("bp_multiplier", 100.0))

# Z-window
st.sidebar.subheader("Analytics windows")
z_window = st.sidebar.selectbox("Rolling z-score window (days)",
                                 [20, 60, 120, 250, "custom"],
                                 index=1)
if z_window == "custom":
    z_window = st.sidebar.number_input("Custom z window", 5, 1000,
                                       int(cfg["analytics"].get("zscore_window_default", 60)))
z_window = int(z_window)

roll_corr_w = st.sidebar.slider("Rolling correlation window",
                                 10, 250, int(cfg["analytics"].get("rolling_corr_window_default", 60)))
roll_beta_w = st.sidebar.slider("Rolling beta window",
                                 10, 250, int(cfg["analytics"].get("rolling_beta_window_default", 60)))


# =============================================================================
# Split per-source blocks (apply date filter to aligned, then split)
# =============================================================================
saron_blocks = split_classified(aligned_f, "saron",   reports["saron"].classified) if "saron"   in frames else {"outright":pd.DataFrame(),"spread":pd.DataFrame(),"fly":pd.DataFrame()}
eur_blocks   = split_classified(aligned_f, "euribor", reports["euribor"].classified) if "euribor" in frames else {"outright":pd.DataFrame(),"spread":pd.DataFrame(),"fly":pd.DataFrame()}

# Derive EURIBOR spreads/flies if not provided in source
if eur_blocks["spread"].empty and not eur_blocks["outright"].empty:
    eur_blocks["spread"] = derive_spreads(eur_blocks["outright"], prefix="EUR_3MS")
if eur_blocks["fly"].empty and not eur_blocks["outright"].empty:
    eur_blocks["fly"] = derive_flies(eur_blocks["outright"], prefix="EUR_3MF")

# Working copies in BPS where appropriate
saron_out_bps = to_bps(saron_blocks["outright"], bp_mult)
saron_spr_bps = to_bps(saron_blocks["spread"],   bp_mult)
saron_fly_bps = to_bps(saron_blocks["fly"],      bp_mult)
eur_out_bps   = to_bps(eur_blocks["outright"],   bp_mult)
eur_spr_bps   = to_bps(eur_blocks["spread"],     bp_mult)
eur_fly_bps   = to_bps(eur_blocks["fly"],        bp_mult)


# =============================================================================
# Tabs
# =============================================================================
tabs = st.tabs([
    "🧪 Data overview",
    "🇨🇭 SARON monitor",
    "🇪🇺 EURIBOR monitor",
    "🔗 EURIBOR impact on SARON",
    "🎯 Trade scanner",
    "📊 Backtest",
    "🗓 Meeting impact",
    "ℹ️  Methodology",
])


# =============================================================================
# TAB 1 -- DATA OVERVIEW & QUALITY CHECK
# =============================================================================
with tabs[0]:
    st.subheader("Files & detection")

    src_rows = []
    for k, r in reports.items():
        src_rows.append({
            "source": k, "path": r.path, "format": r.format,
            "sheet": r.sheet or "—",
            "rows": r.rows, "cols": r.cols,
            "date_min": r.date_min.date() if r.date_min is not None else None,
            "date_max": r.date_max.date() if r.date_max is not None else None,
            "freq": r.freq_guess, "unit": r.unit_guess,
            "outright_n": len(r.classified["outright"]),
            "spread_n":   len(r.classified["spread"]),
            "fly_n":      len(r.classified["fly"]),
            "unclassified": ", ".join(map(str, r.unclassified)) or "—",
            "warnings": len(r.warnings),
        })
    st.dataframe(pd.DataFrame(src_rows), use_container_width=True, hide_index=True)

    # data-integrity warning specifically about identical Euribor/Saron ER columns
    # (the original saron_data.csv had this issue -- left here as defensive check)
    if "saron" in frames and "euribor" in frames:
        s_cols = [c for c in frames["saron"].columns if c.lower().startswith(("er","fsr"))]
        e_cols = [c for c in frames["euribor"].columns if c.lower().startswith(("er","fsr"))]
        common = [c for c in s_cols if c in e_cols]
        identical = []
        for c in common:
            a, b = frames["saron"][c].align(frames["euribor"][c], join="inner")
            if len(a) > 50 and (a - b).abs().sum() < 1e-9:
                identical.append(c)
        if identical:
            st.error(
                f"⚠️ **Data integrity:** {len(identical)} column(s) are bit-identical between the SARON "
                f"and EURIBOR files: `{', '.join(identical[:6])}{'…' if len(identical)>6 else ''}`. "
                f"This means the SARON file is actually carrying Euribor data. Replace `data/Saron_Data.csv` "
                f"with true SARON futures (FSR) data."
            )

    st.subheader("Detected column classification")
    col_a, col_b = st.columns(2)
    for col, src in zip((col_a, col_b), ("saron", "euribor")):
        if src not in reports: continue
        with col:
            st.markdown(f"**{src.upper()}**")
            cls = reports[src].classified
            st.write("Outrights:", ", ".join(map(str, cls["outright"])) or "—")
            st.write("Spreads:",   ", ".join(map(str, cls["spread"])) or "—")
            st.write("Flies:",     ", ".join(map(str, cls["fly"])) or "—")
            if reports[src].unclassified:
                st.warning(f"Unclassified: {reports[src].unclassified}")

    st.subheader("Missing values (top 20 columns by NA count)")
    miss_rows = []
    for k, r in reports.items():
        for c, n in r.missing_by_col.items():
            miss_rows.append({"source": k, "column": c, "missing": n})
    miss_df = pd.DataFrame(miss_rows).sort_values("missing", ascending=False).head(20)
    st.dataframe(miss_df, use_container_width=True, hide_index=True)

    st.subheader("Warnings panel")
    any_w = False
    for k, r in reports.items():
        for w in r.warnings:
            any_w = True
            st.warning(f"[{k}] {w}")
    if not any_w:
        st.success("No data-quality warnings.")

    st.subheader("Aligned dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows (aligned)", f"{len(aligned_f):,}")
    c2.metric("Columns",         f"{aligned_f.shape[1]}")
    c3.metric("Span",            f"{(aligned_f.index.max()-aligned_f.index.min()).days} days")

    st.download_button(
        "⬇️ Download cleaned aligned dataset (CSV)",
        data=aligned_f.to_csv().encode(),
        file_name="aligned_dataset.csv", mime="text/csv",
    )


# =============================================================================
# Helper to build the monitor view for either SARON or EURIBOR
# =============================================================================
def _market_monitor(label: str, out_bps: pd.DataFrame, spr_bps: pd.DataFrame, fly_bps: pd.DataFrame):
    sub = st.radio("View", ["Outrights", "Spreads", "Flies"], horizontal=True, key=f"{label}_view")
    src = {"Outrights": out_bps, "Spreads": spr_bps, "Flies": fly_bps}[sub]

    if src.empty:
        st.info(f"No {sub.lower()} data for {label}.")
        return

    cols = st.multiselect("Select instruments", list(src.columns),
                          default=list(src.columns)[:8], key=f"{label}_{sub}_cols")
    if not cols:
        st.info("Pick at least one instrument.")
        return
    sub_df = src[cols]

    # Levels
    st.plotly_chart(lines(sub_df, f"{label} {sub} — level (bps)", "bps"),
                    use_container_width=True)

    # Daily change of first selected instrument
    chg = changes(sub_df)
    if cols:
        st.plotly_chart(bar_changes(chg[cols[0]].dropna(), f"{label} {cols[0]} — daily change (bps)"),
                        use_container_width=True)

    # Rolling z-score
    z = rolling_zscore(sub_df, window=z_window)
    st.plotly_chart(zscore_chart(z, f"{label} {sub} — rolling z ({z_window}d)"),
                    use_container_width=True)

    # Summary table
    st.markdown("**Current snapshot**")
    snap = summary_table(src, z_window=z_window)
    if not snap.empty:
        # color formatting via pandas Styler (Streamlit honors this)
        sty = snap.style.format("{:.2f}").background_gradient(
            subset=[c for c in snap.columns if c.startswith("Pct")], cmap="RdYlGn", vmin=0, vmax=1
        ).background_gradient(subset=[f"Z_{z_window}d"], cmap="RdBu_r", vmin=-3, vmax=3)
        st.dataframe(sty, use_container_width=True)

    # Current heatmap (just z-score for the latest date)
    if not src.empty and z_window < len(src):
        latest_z = rolling_zscore(src, z_window).iloc[-1]
        st.plotly_chart(vector_heatmap(latest_z, f"{label} {sub} — current z-scores"),
                        use_container_width=True)


# =============================================================================
# TAB 2 -- SARON MONITOR
# =============================================================================
with tabs[1]:
    st.subheader("SARON market monitor")
    _market_monitor("SARON", saron_out_bps, saron_spr_bps, saron_fly_bps)


# =============================================================================
# TAB 3 -- EURIBOR MONITOR
# =============================================================================
with tabs[2]:
    st.subheader("EURIBOR market monitor")
    _market_monitor("EURIBOR", eur_out_bps, eur_spr_bps, eur_fly_bps)


# =============================================================================
# TAB 4 -- EURIBOR IMPACT ON SARON
# =============================================================================
with tabs[3]:
    st.subheader("EURIBOR impact on SARON")

    side_a, side_b = st.columns([1, 1])
    with side_a:
        instr_kind = st.radio("Instrument kind",
                              ["Spread vs Spread", "Fly vs Fly", "Outright vs Outright"],
                              horizontal=True)
    with side_b:
        chg_freq = st.radio("Change frequency", ["levels", "1d Δ", "5d Δ", "20d Δ"],
                            horizontal=True)

    s_block = {"Spread vs Spread": saron_spr_bps, "Fly vs Fly": saron_fly_bps,
               "Outright vs Outright": saron_out_bps}[instr_kind]
    e_block = {"Spread vs Spread": eur_spr_bps,   "Fly vs Fly": eur_fly_bps,
               "Outright vs Outright": eur_out_bps}[instr_kind]

    def _transform(df: pd.DataFrame) -> pd.DataFrame:
        if chg_freq == "levels": return df
        n = {"1d Δ": 1, "5d Δ": 5, "20d Δ": 20}[chg_freq]
        return changes(df, n)

    s_use = _transform(s_block); e_use = _transform(e_block)

    if s_use.empty or e_use.empty:
        st.info("Need both SARON and EURIBOR data for this view.")
    else:
        # 1) Correlation matrix
        st.markdown("### Correlation matrix")
        corr = cross_correlation_matrix(s_use, e_use)
        st.plotly_chart(heatmap(corr, f"SARON ({instr_kind}) vs EURIBOR — {chg_freq} correlation"),
                        use_container_width=True)

        # 2) Lead-lag analysis (always on daily changes regardless of view)
        st.markdown("### Lead-lag analysis (daily changes)")
        st.caption("Positive lag = EURIBOR moved **k** business days **before** SARON. "
                   "Negative lag = SARON moved first.")
        s_chg_d = changes(s_block); e_chg_d = changes(e_block)
        sel_saron = st.selectbox("SARON instrument to inspect lead-lag",
                                 list(s_block.columns), key="ll_saron")
        if sel_saron:
            ll = lead_lag_matrix(s_chg_d[[sel_saron]], e_chg_d, max_lag=10)
            mat = ll[sel_saron]
            st.plotly_chart(heatmap(mat, f"Lead-lag corr for {sel_saron} (rows=lag, cols=EURIBOR)"),
                            use_container_width=True)
            # find best
            flat = mat.stack(future_stack=True).dropna() if not mat.empty else pd.Series(dtype=float)
            if not flat.empty:
                best_idx = flat.abs().idxmax()
                st.success(
                    f"**Strongest signal:** lag={best_idx[0]:+d} business days "
                    f"({'EURIBOR leads' if best_idx[0]>0 else 'SARON leads' if best_idx[0]<0 else 'contemporaneous'}), "
                    f"EURIBOR instrument **{best_idx[1]}**, corr = {flat.loc[best_idx]:+.3f}"
                )

        # 3) Rolling correlation
        st.markdown("### Rolling correlation (selected pair)")
        c_s, c_e = st.columns(2)
        sel_s = c_s.selectbox("SARON", list(s_block.columns), key="pair_s")
        sel_e = c_e.selectbox("EURIBOR", list(e_block.columns), key="pair_e")
        if sel_s and sel_e:
            rcorr = rolling_correlation(s_block[sel_s], e_block[sel_e], roll_corr_w)
            st.plotly_chart(
                lines(rcorr.to_frame(f"corr({sel_s}, {sel_e})"),
                      f"Rolling correlation ({roll_corr_w}d) — {sel_s} vs {sel_e}",
                      "correlation"),
                use_container_width=True,
            )

            # 4) Static regression + scatter
            st.markdown("### Single-factor regression")
            ols = static_ols(s_block[sel_s], e_block[sel_e])
            if ols:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("α (bps)", f"{ols.alpha:.2f}")
                m2.metric("β",       f"{ols.beta:.3f}")
                m3.metric("R²",      f"{ols.r2:.2%}")
                m4.metric("n obs",   f"{ols.nobs}")
                st.caption(f"t(α)={ols.t_alpha:.2f}, p(α)={ols.p_alpha:.3f}, "
                           f"t(β)={ols.t_beta:.2f}, p(β)={ols.p_beta:.3f}")
                st.plotly_chart(regression_scatter(s_block[sel_s], e_block[sel_e],
                                                   f"{sel_s} vs {sel_e}"),
                                use_container_width=True)

            # 5) Rolling regression panel
            st.markdown("### Rolling regression diagnostics")
            rol = rolling_ols(s_block[sel_s], e_block[sel_e], window=roll_beta_w)
            st.plotly_chart(rolling_regression_panel(rol,
                f"Rolling OLS ({roll_beta_w}d): {sel_s} = α + β · {sel_e}"),
                            use_container_width=True)

        # 6) Multi-factor
        st.markdown("### Multi-factor regression")
        sel_y  = st.selectbox("Dependent SARON variable", list(s_block.columns), key="mf_y")
        sel_xs = st.multiselect("EURIBOR explanatory variables", list(e_block.columns),
                                default=list(e_block.columns)[:3], key="mf_xs")
        robust = st.checkbox("Robust (HC1) standard errors", value=False)
        if sel_y and sel_xs:
            mres = multi_ols(s_block[sel_y], e_block[sel_xs], robust=robust)
            if mres is None:
                st.warning("Not enough data after dropping NaNs.")
            else:
                if mres.overfit_warning:
                    st.warning("⚠️ " + mres.overfit_warning)
                m1, m2, m3 = st.columns(3)
                m1.metric("R²",      f"{mres.r2:.2%}")
                m2.metric("adj R²",  f"{mres.r2_adj:.2%}")
                m3.metric("n obs",   f"{mres.nobs}")
                coefs = pd.DataFrame({
                    "coef":   mres.params,
                    "t-stat": mres.tvalues,
                    "p-val":  mres.pvalues,
                })
                st.dataframe(coefs.round(4), use_container_width=True)
                resid_z = ((mres.residuals - mres.residuals.rolling(60).mean())
                           / mres.residuals.rolling(60).std(ddof=0))
                st.plotly_chart(
                    lines(pd.concat([mres.residuals.rename("residual"),
                                     resid_z.rename("residual z (60d)")], axis=1),
                          "Multi-factor residual"),
                    use_container_width=True,
                )


# =============================================================================
# TAB 5 -- TRADE SCANNER
# =============================================================================
with tabs[4]:
    st.subheader("Trade-candidate scanner")
    st.caption("**These are candidate trades, not recommendations.** "
               "Confidence is a weighted composite of residual extremity, correlation, "
               "beta stability, lead-lag confirmation, backtest hit-rate, and percentile extremity.")

    sc_a, sc_b, sc_c = st.columns(3)
    with sc_a:
        scan_kind = st.radio("Instrument kind", ["Spreads", "Flies"], horizontal=True)
    with sc_b:
        pair_strategy = st.selectbox("Pair strategy",
                                     ["best", "same_index", "all"],
                                     help="best=highest |corr| per SARON; same_index=match by trailing number; "
                                          "all=cartesian product (slow)")
    with sc_c:
        regime = st.selectbox("Regime filter", ["Full sample", "Last 1y", "Last 6m", "Custom"])

    # Regime filter
    saron_for_scan = {"Spreads": saron_spr_bps, "Flies": saron_fly_bps}[scan_kind].copy()
    euribor_for_scan = {"Spreads": eur_spr_bps, "Flies": eur_fly_bps}[scan_kind].copy()
    if regime != "Full sample" and not saron_for_scan.empty:
        end = saron_for_scan.index.max()
        if regime == "Last 1y": start = end - pd.Timedelta(days=365)
        elif regime == "Last 6m": start = end - pd.Timedelta(days=182)
        else:
            d1, d2 = st.date_input("Custom regime window",
                                   value=(saron_for_scan.index.min().date(), end.date()))
            start, end = pd.Timestamp(d1), pd.Timestamp(d2)
        saron_for_scan = saron_for_scan.loc[start:end]
        euribor_for_scan = euribor_for_scan.loc[start:end]

    # Weight overrides
    with st.expander("Confidence-score weights"):
        w = {}
        defaults = cfg["signal_weights"]
        cs = st.columns(6)
        for col, (k, v) in zip(cs, defaults.items()):
            w[k] = col.number_input(k, 0.0, 1.0, float(v), 0.05)
        s = sum(w.values()) or 1.0
        if abs(s - 1.0) > 0.001:
            st.caption(f"Weights sum = {s:.2f} (will be used as-is)")

    # Thresholds
    with st.expander("Signal thresholds"):
        t_def = cfg["signal_thresholds"]
        tc = st.columns(3)
        thresholds = {
            "entry_z": tc[0].number_input("entry_z", 0.5, 5.0, float(t_def.get("entry_z", 2.0)), 0.1),
            "exit_z":  tc[1].number_input("exit_z",  0.0, 3.0, float(t_def.get("exit_z", 0.5)),  0.1),
            "stop_z":  tc[2].number_input("stop_z",  1.0, 6.0, float(t_def.get("stop_z", 3.0)),  0.1),
        }

    if saron_for_scan.empty or euribor_for_scan.empty:
        st.info("Need both SARON and EURIBOR data.")
    else:
        with st.spinner("Scanning..."):
            scan = scan_residual_signals(saron_for_scan, euribor_for_scan, w, thresholds,
                                          rolling_window=roll_beta_w,
                                          pair_strategy=pair_strategy)

        if scan.empty:
            st.info("No candidates produced.")
        else:
            # filter and format
            num_cols = ["current_level","historical_mean","z_score","percentile_1y","percentile_2y",
                        "beta","fitted","residual","residual_z","rolling_corr","rolling_beta_std",
                        "lead_lag_corr_best","lead_lag_best_k","entry_level","target_level","stop_level",
                        "hit_ratio","max_dd","avg_hold_days","n_trades","confidence"]
            display = scan.copy()
            sty = display.style.format({c: "{:.3f}" for c in num_cols}, na_rep="—")
            sty = sty.background_gradient(subset=["confidence"], cmap="Greens", vmin=0, vmax=100)
            sty = sty.background_gradient(subset=["residual_z"], cmap="RdBu_r", vmin=-4, vmax=4)
            st.dataframe(sty, use_container_width=True, height=520)

            # download
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="xlsxwriter") as xw:
                scan.to_excel(xw, index=False, sheet_name="signals")
            st.download_button("⬇️ Download signals (XLSX)", buf.getvalue(),
                               file_name=f"signals_{scan_kind.lower()}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        # Impulse panel
        st.markdown("### EURIBOR impulse / catch-up table")
        st.caption("Flags moments where EURIBOR has moved sharply over `window_d` days but the "
                   "beta-implied SARON response has not yet materialised.")
        ic1, ic2 = st.columns(2)
        imp_w = ic1.slider("Impulse window (bd)", 1, 20, int(cfg["signal_thresholds"].get("impulse_window_d", 3)))
        imp_m = ic2.slider("Min EURIBOR move (bps)", 0.0, 50.0,
                           float(cfg["signal_thresholds"].get("impulse_min_bps", 5.0)), 0.5)
        imp = euribor_impulse(saron_for_scan, euribor_for_scan,
                              window_d=imp_w, min_bps=imp_m, bp_mult=1.0,
                              rolling_beta_window=roll_beta_w)
        if imp.empty:
            st.info("No impulse signals at current thresholds.")
        else:
            st.dataframe(imp.style.format("{:.2f}", na_rep="—").background_gradient(
                subset=["catch_up_bps"], cmap="RdYlGn"
            ), use_container_width=True)

        # Fly consistency
        if scan_kind == "Flies":
            st.markdown("### Fly consistency (SARON fly vs adjacent SARON spreads)")
            fc = fly_consistency(saron_for_scan, saron_spr_bps.loc[saron_for_scan.index],
                                  rolling_window=roll_beta_w)
            if fc.empty:
                st.info("Insufficient matched spreads to build the consistency check.")
            else:
                st.dataframe(fc.style.format("{:.3f}").background_gradient(
                    subset=["residual_z"], cmap="RdBu_r", vmin=-3, vmax=3
                ), use_container_width=True)


# =============================================================================
# TAB 6 -- BACKTEST
# =============================================================================
with tabs[5]:
    st.subheader("Residual mean-reversion backtest")
    st.caption("Long SARON / short β·EURIBOR when residual_z < −entry; opposite when > +entry. "
               "Rolling β is causal (uses only past data). One-bar execution delay applied.")

    bc1, bc2 = st.columns(2)
    with bc1:
        bt_kind = st.radio("Instrument kind", ["Spreads", "Flies"], horizontal=True, key="bt_kind")
        s_pool = {"Spreads": saron_spr_bps, "Flies": saron_fly_bps}[bt_kind]
        e_pool = {"Spreads": eur_spr_bps,   "Flies": eur_fly_bps}[bt_kind]
        sel_s_bt = st.selectbox("SARON instrument", list(s_pool.columns), key="bt_s")
    with bc2:
        sel_e_bt = st.selectbox("EURIBOR proxy", list(e_pool.columns), key="bt_e")

    bt_d = cfg["backtest_defaults"]
    p1, p2, p3, p4 = st.columns(4)
    entry_z_bt = p1.number_input("entry_z", 0.5, 5.0, float(bt_d.get("entry_z", 2.0)), 0.1, key="bt_ez")
    exit_z_bt  = p2.number_input("exit_z",  0.0, 3.0, float(bt_d.get("exit_z",  0.5)), 0.1, key="bt_xz")
    stop_z_bt  = p3.number_input("stop_z",  1.0, 6.0, float(bt_d.get("stop_z",  3.0)), 0.1, key="bt_sz")
    max_hold   = p4.number_input("max_hold (bd)", 1, 250, int(bt_d.get("max_hold_days", 30)), key="bt_mh")

    p5, p6, p7 = st.columns(3)
    tcost      = p5.number_input("tcost (bps round-trip)", 0.0, 10.0,
                                  float(bt_d.get("tcost_bps", 0.5)), 0.1, key="bt_tc")
    rbw        = p6.number_input("rolling β window (bd)", 10, 250,
                                  int(bt_d.get("rolling_beta_window", 60)), key="bt_rbw")
    onebar     = p7.checkbox("one-bar execution lag", value=True, key="bt_lag")

    if sel_s_bt and sel_e_bt and not s_pool.empty:
        bt = backtest_residual_meanrev(
            s_pool[sel_s_bt], e_pool[sel_e_bt],
            rolling_beta_window=int(rbw),
            entry_z=entry_z_bt, exit_z=exit_z_bt, stop_z=stop_z_bt,
            max_hold_days=int(max_hold), tcost_bps=tcost,
            bp_multiplier=1.0,                 # already in bps
            one_bar_delay=onebar,
        )
        s = bt.stats
        mc = st.columns(6)
        mc[0].metric("Trades",       f"{s.get('n_trades',0)}")
        mc[1].metric("Win rate",     f"{s.get('win_rate',float('nan')):.0%}"
                     if s.get('win_rate') is not None and not np.isnan(s.get('win_rate', np.nan)) else "—")
        mc[2].metric("Total P&L",    f"{s.get('total_pnl_bps',0):+.1f} bps")
        mc[3].metric("Sharpe (ann)", f"{s.get('sharpe',float('nan')):.2f}"
                     if not np.isnan(s.get('sharpe', np.nan)) else "—")
        mc[4].metric("Max DD",       f"{s.get('max_dd_bps',0):.1f} bps")
        mc[5].metric("Position",     {1:"LONG", -1:"SHORT", 0:"FLAT"}.get(s.get('current_position', 0), "—"))

        st.plotly_chart(backtest_chart(bt.equity, bt.trades, level=s_pool[sel_s_bt],
                                        title=f"Backtest: {sel_s_bt} vs {sel_e_bt}"),
                        use_container_width=True)

        st.markdown("**Trade list**")
        if bt.trades.empty:
            st.info("No trades produced.")
        else:
            tt = bt.trades.copy()
            tt["entry_date"] = tt["entry_date"].dt.date
            tt["exit_date"]  = tt["exit_date"].dt.date
            st.dataframe(tt.style.format({
                "entry_z":"{:+.2f}","exit_z":"{:+.2f}",
                "entry_S":"{:.2f}","exit_S":"{:.2f}",
                "entry_E":"{:.2f}","exit_E":"{:.2f}",
                "hedge_beta":"{:+.3f}","pnl_bps":"{:+.2f}",
                "hold_days":"{:.0f}",
            }).background_gradient(subset=["pnl_bps"], cmap="RdYlGn", vmin=-20, vmax=20),
                          use_container_width=True, height=350)
            st.download_button("⬇️ Download trade list (CSV)",
                               bt.trades.to_csv(index=False).encode(),
                               file_name=f"backtest_{sel_s_bt}_{sel_e_bt}.csv", mime="text/csv")


# =============================================================================
# TAB 7 -- MEETING IMPACT
# =============================================================================
with tabs[6]:
    st.subheader("Meeting impact — reference visuals")
    pngs = cfg.get("meeting_pngs", [])
    cols = st.columns(2)
    for i, fname in enumerate(pngs):
        p = Path(cfg["data_dir"]) / fname
        with cols[i % 2]:
            if p.exists():
                st.image(str(p), caption=fname, use_container_width=True)
            else:
                st.warning(f"Missing: {p}")

    st.divider()
    st.subheader("Event study (data-driven)")
    md_path = Path(cfg["data_dir"]) / cfg.get("meeting_dates_file", "meeting_dates.csv")
    if md_path.exists():
        try:
            meet = pd.read_csv(md_path, parse_dates=["date"])
        except Exception as e:
            st.error(f"Could not parse {md_path}: {e}")
            meet = pd.DataFrame()
    else:
        meet = pd.DataFrame()

    if meet.empty:
        st.info(
            "No `meeting_dates.csv` found in the data folder. To enable event-study charts, "
            "drop a CSV with columns:\n\n"
            "`date, central_bank, event_name, expected_move, actual_move, notes`\n\n"
            "Then this section will compute T−5..T+5 average moves around each meeting "
            "for every SARON spread/fly and EURIBOR spread/fly."
        )
    else:
        cb = st.selectbox("Central bank", sorted(meet["central_bank"].dropna().unique()))
        meet_cb = meet[meet["central_bank"] == cb].dropna(subset=["date"])
        st.write(f"{len(meet_cb)} {cb} meeting dates in window {date_from}..{date_to}")

        inst_kind_es = st.radio("Instrument kind", ["SARON spreads","SARON flies","EURIBOR spreads","EURIBOR flies"],
                                horizontal=True, key="es_kind")
        block_map = {"SARON spreads": saron_spr_bps, "SARON flies": saron_fly_bps,
                     "EURIBOR spreads": eur_spr_bps, "EURIBOR flies": eur_fly_bps}
        block = block_map[inst_kind_es]
        sel_es = st.selectbox("Instrument", list(block.columns), key="es_inst")

        if sel_es and not block.empty:
            window_pre, window_post = 5, 5
            series = block[sel_es]
            windows = []
            for _, row in meet_cb.iterrows():
                d = pd.Timestamp(row["date"])
                if d not in series.index:
                    # fallback: nearest business day
                    if series.index.searchsorted(d) >= len(series.index): continue
                    d = series.index[series.index.searchsorted(d)]
                idx = series.index.get_loc(d)
                lo = idx - window_pre; hi = idx + window_post
                if lo < 0 or hi >= len(series): continue
                w = series.iloc[lo:hi+1].values - series.iloc[idx]
                windows.append(pd.Series(w, index=range(-window_pre, window_post+1), name=str(d.date())))
            if not windows:
                st.info("No meeting falls inside the data window for this instrument.")
            else:
                evt = pd.concat(windows, axis=1)
                avg = evt.mean(axis=1)
                st.plotly_chart(lines(pd.concat([avg.rename("mean Δ from T=0")], axis=1).join(evt),
                                       f"Event study around {cb} meetings — {sel_es}",
                                       "bps from T=0"),
                                use_container_width=True)


# =============================================================================
# TAB 8 -- METHODOLOGY
# =============================================================================
with tabs[7]:
    st.subheader("Methodology & formulas")
    st.markdown("""
**Outright**: individual generic 3-month STIR future, expressed as **price** (100 − implied 3m rate).
A spread/fly **in price units of 0.01** equals **1 bp**.

**3-month spread**  
$$\\text{spread}_i = \\text{contract}_i - \\text{contract}_{i+1}$$

**3-month fly**  
$$\\text{fly}_i = \\text{contract}_i - 2\\cdot \\text{contract}_{i+1} + \\text{contract}_{i+2}$$

All rolling statistics use **causal windows**: at time *t*, only observations on/before *t* are used.

**Rolling z-score** (window *w*):  
$$z_t = \\frac{x_t - \\bar{x}_{t-w+1..t}}{\\sigma_{t-w+1..t}}$$

**Lead-lag correlation**:  
$$\\rho(k) = \\text{corr}\\big(\\Delta \\text{SARON}_t,\\ \\Delta\\text{EURIBOR}_{t-k}\\big)$$
Positive *k* ⇒ EURIBOR moves **first**, SARON follows.

**Single-factor regression** (per SARON instrument):  
$$\\text{SARON}_t = \\alpha + \\beta\\cdot\\text{EURIBOR}_t + \\varepsilon_t$$
- Rolling α, β re-fit each day on the last *w* observations.
- Residual z-score uses a rolling mean/std on the residual series.

**Mean-reversion signal**: residual_z > +entry → SARON rich vs EURIBOR (short SARON, long β·EURIBOR);
residual_z < −entry → SARON cheap (long SARON, short β·EURIBOR). Exit on |z| ≤ exit_z, stop on |z| ≥ stop_z,
or max-hold reached.

**Impulse / catch-up**:  
$$\\text{catch\\_up}_t = \\beta_t \\cdot \\Delta \\text{EURIBOR}^{(d)}_t - \\Delta \\text{SARON}^{(d)}_t$$
Flags moments where EURIBOR moved sharply but SARON has not yet responded by the rolling-beta amount.

**Backtest**: rolling β at *t* uses data up to *t*; trade decisions at *t* execute at *t+1* close (one-bar delay).
P&L in bps; tcost charged on round-trip exit.

**Confidence score** (each component scaled to 0..1, then weighted):
- abs_residual_z  → extremity of dislocation
- rolling_correlation  → relationship strength
- rolling_beta_stability  → 1 − CV(β) over last 60d
- lead_lag_confirmation  → bonus when EURIBOR is leading (k>0)
- backtest_hit_rate  → remap 0.4..0.7 → 0..1
- percentile_extremity  → distance from 0.5 on 1y/2y percentiles

Weights are editable in the scanner tab.
""")
