# SARON ↔ EURIBOR 3-Month Spread / Fly Dashboard

Professional Streamlit dashboard for trading **SARON 3-month spreads and flies**,
benchmarked against **EURIBOR 3-month spreads and flies**. Built for the workflow:

1. Inspect both curves in bps.
2. Quantify the historical impact of EURIBOR on SARON (correlation, lead-lag, beta).
3. Generate ranked **candidate trades** with a transparent confidence score.
4. Backtest the signal causally.
5. Cross-check against past central-bank meeting reactions.

> **Important:** Every trade idea in the scanner is a **candidate**, not a recommendation.
> All historical metrics are based on a small sample (~2.5 years of data). Use this as
> one input to a discretionary trading process.

---

## 1. Install

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Drop data files into `data/`

The folder should contain (case-insensitive, exact filenames match `config.yaml`):

```
data/
├── Saron_Data.csv                              # SARON FSR1..FSR15 outrights + 3MS_x + 3MF_x
├── Euribor_Data.csv                            # Euribor ER1..ER24 outrights
├── CHF_DATA.xlsx                               # CHF/USD OHLC (context only)
├── Saron_3month_spread_meeting_impact.png      # reference visuals
├── Saron_3month_fly_meeting_impact.png
├── Saron_6month_spread_meeting_impact.png
├── Saron_6month_fly_meeting_impact.png
└── meeting_dates.csv                           # OPTIONAL — see §6
```

Both CSV and XLSX are accepted for the curves. The first column is auto-detected as the date.

## 3. Run

```bash
streamlit run app.py
```

Streamlit will print a localhost URL (default `http://localhost:8501`).

## 4. Editing column mapping (`config.yaml`)

If a column gets misclassified (e.g. the SARON file has a custom contract code), edit
`config.yaml`. The relevant keys per source are:

```yaml
files:
  saron:
    filename: "Saron_Data.csv"
    date_column: "Timestamp"
    drop_columns: ["Unnamed: 16", "Unnamed: 31"]    # separator/blank columns
    outright_columns: ["FSR1","FSR2",...,"FSR15"]   # ordered front-to-back
    spread_columns:   ["3MS_1",...,"3MS_14"]        # leave [] to auto-derive
    fly_columns:      ["3MF_1",...,"3MF_13"]        # leave [] to auto-derive
    unit: "price"                                   # price | rate_pct | rate_bps | unknown
```

When `spread_columns` or `fly_columns` is left empty the dashboard derives them from the
outrights using the standard definitions (see §5). The order of `outright_columns`
**must be front to back**, because spread/fly indices are derived from adjacency.

Other sidebar-overridable settings live under `analytics`, `signal_weights`,
`signal_thresholds`, and `backtest_defaults`.

## 5. What's computed

**Outright** = single 3M STIR future, expressed as **price** (100 − implied 3m rate).
A price difference of **0.01 = 1 bp**.

**3-month spread**:
```
spread_i = contract_i − contract_{i+1}
```

**3-month fly**:
```
fly_i    = contract_i − 2·contract_{i+1} + contract_{i+2}
```

All rolling stats are **causal** (window ends at *t*, no future).

| Metric                | Formula / Definition                                                                   |
|-----------------------|----------------------------------------------------------------------------------------|
| z-score (window *w*)  | (xₜ − mean over [t−w+1..t]) / std over [t−w+1..t]                                      |
| Percentile (window *w*)| Rank of xₜ inside trailing window                                                     |
| Lead-lag corr at *k*  | corr(ΔSARONₜ, ΔEURIBORₜ₋ₖ); *k > 0* ⇒ EURIBOR leads                                    |
| Static OLS            | SARONₜ = α + β·EURIBORₜ + εₜ (statsmodels, optional HC1)                              |
| Rolling OLS           | Closed-form α, β re-fit each day on last *w* observations (no lookahead)               |
| Multi-factor OLS      | y = α + Σᵢ βᵢ·xᵢ; warns when n/k < 10                                                  |
| Residual z            | Rolling z-score of OLS residual (same window)                                          |
| Confidence score      | Weighted sum of 6 components, each clipped to [0,1], → 0..100                          |

**Confidence components** (default weights, edit in sidebar):

| Component               | Weight | What it measures                                       |
|-------------------------|:------:|--------------------------------------------------------|
| `abs_residual_z`        | 0.25   | Extremity of dislocation, saturated at 4               |
| `rolling_correlation`   | 0.20   | Strength of recent relationship                        |
| `rolling_beta_stability`| 0.20   | 1 − CV(β) over last 60d                                |
| `lead_lag_confirmation` | 0.15   | EURIBOR-leads bonus on best lag corr                   |
| `backtest_hit_rate`     | 0.10   | Remap of hit rate from [0.4, 0.7] → [0, 1]             |
| `percentile_extremity`  | 0.10   | Max(distance from 0.5) on 1y and 2y percentiles        |

## 6. Trade-candidate scanner (§5 of the spec)

Generated per SARON instrument by:

1. **Pair** with an EURIBOR proxy (`best` = highest |corr|, `same_index` = match trailing number, `all` = cartesian).
2. **Rolling OLS** for current β, α, fitted, residual, residual z.
3. **Lead-lag** corr of daily changes at lags −10..+10.
4. **Quick backtest** of the residual mean-reversion strategy → hit rate / DD.
5. **Confidence** = weighted composite (see above).
6. **Direction** assigned only when |residual_z| > entry_z threshold:
   - residual_z > +entry_z ⇒ *SHORT SARON (rich vs EURIBOR)*
   - residual_z < −entry_z ⇒ *LONG SARON (cheap vs EURIBOR)*

Additional scanner panels:

- **EURIBOR impulse / catch-up**: when EURIBOR moves >X bps over *N* business days,
  `catch_up = β·EUR_move − SARON_move`. Flags SARON catch-up trades.
- **Fly consistency**: regresses each SARON fly on the adjacent SARON spread differential
  and flags large residual z-scores (potential structural breaks).

## 7. Backtest (§6 of the spec)

Position rule on the *aligned-and-bps-converted* level series:

```
if pos == 0:
    if  residual_z < -entry_z: pos = +1   (LONG  SARON, SHORT β·EURIBOR)
    if  residual_z > +entry_z: pos = -1   (SHORT SARON, LONG  β·EURIBOR)
elif pos != 0:
    if |residual_z| <= exit_z          → exit  (mean-reversion)
    if  residual_z >=  stop_z and pos==-1 → stop
    if  residual_z <= -stop_z and pos==+1 → stop
    if  held >= max_hold_days          → time exit
```

P&L (bps) on exit:
```
pnl_S =  pos · (S_exit − S_entry) · 100
pnl_E = -pos · β_entry · (E_exit − E_entry) · 100
pnl   = pnl_S + pnl_E − tcost_bps
```

One-bar execution delay is applied so the signal at *t* trades at *t+1*. Rolling β is
strictly causal — at any date *t* only data ≤ *t* is used.

## 8. Meeting-impact analysis

The four reference PNGs are rendered in the **Meeting impact** tab. To enable the
data-driven event study, add `data/meeting_dates.csv`:

```csv
date,central_bank,event_name,expected_move,actual_move,notes
2024-03-21,SNB,Policy meeting,0,-25,Surprise cut
2024-06-20,SNB,Policy meeting,-25,-25,
...
```

For each meeting, the dashboard then plots T−5 .. T+5 business-day moves of any selected
SARON / EURIBOR spread or fly relative to T=0.

## 9. Project layout

```
project/
├── app.py                    # Streamlit entry point
├── requirements.txt
├── README.md
├── config.yaml               # column mapping + analytics defaults + signal weights
├── src/
│   ├── data_loader.py        # CSV/XLSX, auto-detection, classification, QC
│   ├── data_cleaning.py      # alignment, spread/fly derivation, bps conversion
│   ├── analytics.py          # changes, z-score, percentile, lead-lag, corr matrix
│   ├── regressions.py        # static OLS, rolling OLS, multi-factor OLS
│   ├── signals.py            # scanner, impulse, fly-consistency
│   ├── backtest.py           # causal mean-reversion backtest
│   └── charts.py             # Plotly chart factory (dark theme)
└── data/
    ├── Saron_Data.csv
    ├── Euribor_Data.csv
    ├── CHF_DATA.xlsx
    └── Saron_*_meeting_impact.png
```

## 10. Caveats and where to adjust assumptions

The code is annotated where you may want to change things. Highlights:

- `src/data_cleaning.py :: to_bps()` — uses `bp_multiplier=100`. If your data is already
  in bps or percent, change `bp_multiplier` in `config.yaml`.
- `src/regressions.py :: rolling_ols()` — closed-form OLS for speed. Switch to
  `statsmodels.RollingOLS` if you want HAC standard errors per window.
- `src/backtest.py :: backtest_residual_meanrev()` — `one_bar_delay=True` by default;
  the same-bar execution case is available by toggling it off.
- `src/signals.py :: _score_*` functions — saturation points and remap ranges are
  hard-coded; review and adjust to your risk preferences.
- The dashboard does **not** assume USD/CHF or any currency hedging effect. CHF FX data
  is loaded but used only for context.

## 11. Known data-integrity check

The Data Overview tab runs a sanity check: if any outright column in the SARON file is
**bit-identical** to the matching column in the EURIBOR file, a red banner appears
warning that the SARON file may actually contain Euribor data. This was a real issue
in an earlier version of the input files and the dashboard preserves the check.
