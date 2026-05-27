"""
data_loader.py
--------------
Loads CHF / EURIBOR / SARON files described in config.yaml. Auto-detects
columns when the config leaves them blank. Returns a tidy frame per source
plus a classification report for the data-quality tab.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Config IO
# ---------------------------------------------------------------------------
def load_config(path: str | Path = "config.yaml") -> dict:
    """Load and lightly validate the YAML config."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config.yaml not found at {p.resolve()}")
    with p.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg.setdefault("data_dir", "data")
    cfg.setdefault("analytics", {})
    cfg.setdefault("signal_weights", {})
    cfg.setdefault("signal_thresholds", {})
    cfg.setdefault("backtest_defaults", {})
    return cfg


# ---------------------------------------------------------------------------
# Classification result containers
# ---------------------------------------------------------------------------
@dataclass
class FileReport:
    """Summary of one loaded file, populated for the Data Overview tab."""
    name: str
    path: str
    format: str
    sheet: str | None
    rows: int
    cols: int
    date_min: pd.Timestamp | None
    date_max: pd.Timestamp | None
    freq_guess: str
    missing_by_col: dict[str, int]
    classified: dict[str, list[str]]
    unclassified: list[str]
    unit_guess: str
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_DATE_NAMES = {"date", "timestamp", "time", "dt", "asof", "as_of", "as of"}


def _is_date_column(name: str) -> bool:
    return str(name).strip().lower() in _DATE_NAMES


def _detect_date_column(df: pd.DataFrame, hint: str | None) -> str:
    if hint and hint in df.columns:
        return hint
    for c in df.columns:
        if _is_date_column(c):
            return c
    # fall back: first column that parses as date
    for c in df.columns:
        try:
            pd.to_datetime(df[c].iloc[:50], errors="raise")
            return c
        except Exception:  # noqa: BLE001
            continue
    raise ValueError("No date column found")


def _read_one(path: Path, sheet: str | None) -> pd.DataFrame:
    """Read CSV or XLSX uniformly."""
    if path.suffix.lower() in {".csv", ".tsv"}:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        return pd.read_csv(path, sep=sep, low_memory=False)
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        return pd.read_excel(path, sheet_name=sheet or 0)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Force numeric, tolerating strings like '1.42109E-14'."""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _guess_freq(idx: pd.DatetimeIndex) -> str:
    if len(idx) < 5:
        return "unknown"
    diffs = idx.to_series().diff().dt.days.dropna()
    if diffs.empty:
        return "unknown"
    mode = diffs.mode().iloc[0]
    if mode == 1:
        return "business-day" if (diffs <= 3).mean() > 0.9 else "daily"
    if mode == 7:
        return "weekly"
    if mode in (28, 30, 31):
        return "monthly"
    return f"~{int(mode)}d"


def _guess_unit(values: pd.Series, declared: str | None) -> str:
    """Crude heuristic to flag price vs rate vs bps."""
    if declared and declared != "unknown":
        return declared
    s = values.dropna()
    if s.empty:
        return "unknown"
    med = s.abs().median()
    if 80 < med < 120:        # futures price
        return "price"
    if 0 < med < 30:          # rate in % (or small spread)
        return "rate_pct_or_spread"
    if 30 <= med <= 5000:     # bps
        return "rate_bps"
    return "unknown"


# ---------------------------------------------------------------------------
# Auto-classification of columns when config leaves them blank
# ---------------------------------------------------------------------------
_SPREAD_RX = re.compile(r"(?:^|[_\s])(3ms|spread|spr|sprd|sprdh)[_\s]?(\d+)?", re.I)
_FLY_RX    = re.compile(r"(?:^|[_\s])(3mf|fly|butterfly|bfly)[_\s]?(\d+)?", re.I)
_OUTRIGHT_RX = re.compile(r"^(er|fsr|fei|fed|sf|so)[_\s]?(\d{1,2})$", re.I)


def _auto_classify(columns: list[str]) -> dict[str, list[str]]:
    out = {"outright": [], "spread": [], "fly": [], "other": []}
    for c in columns:
        s = str(c)
        if _FLY_RX.search(s):
            out["fly"].append(c)
        elif _SPREAD_RX.search(s):
            out["spread"].append(c)
        elif _OUTRIGHT_RX.match(s):
            out["outright"].append(c)
        else:
            out["other"].append(c)
    return out


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------
def load_source(cfg: dict, src_key: str) -> tuple[pd.DataFrame, FileReport]:
    """
    Load one logical source (saron / euribor / chf) and return:
      (clean dataframe indexed by date, FileReport for QC tab)
    """
    fcfg = cfg["files"][src_key]
    path = Path(cfg["data_dir"]) / fcfg["filename"]
    warnings: list[str] = []

    if not path.exists():
        raise FileNotFoundError(
            f"Missing file for source '{src_key}': {path.resolve()}"
        )

    raw = _read_one(path, fcfg.get("sheet"))

    # drop the user-specified separator columns
    for c in fcfg.get("drop_columns", []) or []:
        if c in raw.columns:
            raw = raw.drop(columns=c)

    # also drop any pandas auto-generated unnamed columns we missed
    raw = raw.loc[:, ~raw.columns.astype(str).str.startswith("Unnamed:")]

    # date column
    date_col = _detect_date_column(raw, fcfg.get("date_column"))
    raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce", utc=True).dt.tz_localize(None)
    raw = raw.dropna(subset=[date_col]).sort_values(date_col)

    # de-dupe dates (warn)
    if raw[date_col].duplicated().any():
        n = int(raw[date_col].duplicated().sum())
        warnings.append(f"{n} duplicate date rows removed (keeping last).")
        raw = raw.drop_duplicates(subset=[date_col], keep="last")

    raw = raw.set_index(date_col)
    raw.index.name = "date"

    # build classification map -- config wins; auto-detect fills gaps
    declared_out = list(fcfg.get("outright_columns") or [])
    declared_spr = list(fcfg.get("spread_columns") or [])
    declared_fly = list(fcfg.get("fly_columns") or [])
    declared_all = set(declared_out + declared_spr + declared_fly)

    remaining = [c for c in raw.columns if c not in declared_all]
    auto = _auto_classify(remaining)

    out_cols = declared_out + [c for c in auto["outright"] if c not in declared_all]
    spr_cols = declared_spr + [c for c in auto["spread"]  if c not in declared_all]
    fly_cols = declared_fly + [c for c in auto["fly"]     if c not in declared_all]
    other    = [c for c in auto["other"] if c not in declared_all]

    # coerce numeric on every classified column
    numeric_cols = out_cols + spr_cols + fly_cols
    raw = _coerce_numeric(raw, numeric_cols)

    # missing-value report
    missing = {c: int(raw[c].isna().sum()) for c in raw.columns}

    # suspicious jump detection on outrights
    if out_cols:
        levels = raw[out_cols].astype(float)
        d = levels.diff().abs()
        # threshold: 8x median absolute daily change for that column
        for c in out_cols:
            mad = d[c].median()
            if mad and (d[c] > 8 * mad).any():
                spikes = int((d[c] > 8 * mad).sum())
                warnings.append(f"{c}: {spikes} large daily jump(s) (>8x median).")

    unit = _guess_unit(raw[out_cols].stack() if out_cols else pd.Series([], dtype=float),
                       fcfg.get("unit"))

    report = FileReport(
        name=src_key,
        path=str(path),
        format=path.suffix.lstrip("."),
        sheet=fcfg.get("sheet"),
        rows=len(raw),
        cols=raw.shape[1],
        date_min=raw.index.min() if len(raw) else None,
        date_max=raw.index.max() if len(raw) else None,
        freq_guess=_guess_freq(raw.index),
        missing_by_col=missing,
        classified={"outright": out_cols, "spread": spr_cols, "fly": fly_cols},
        unclassified=other,
        unit_guess=unit,
        warnings=warnings,
    )
    return raw, report


def load_all(cfg: dict) -> tuple[dict[str, pd.DataFrame], dict[str, FileReport]]:
    """Load every source in config.files. Returns (frames, reports)."""
    frames: dict[str, pd.DataFrame] = {}
    reports: dict[str, FileReport] = {}
    for key in cfg.get("files", {}):
        try:
            df, rep = load_source(cfg, key)
            frames[key] = df
            reports[key] = rep
        except FileNotFoundError as e:
            # carry forward as a soft warning rather than crashing the app
            reports[key] = FileReport(
                name=key, path=str(e), format="", sheet=None, rows=0, cols=0,
                date_min=None, date_max=None, freq_guess="missing",
                missing_by_col={}, classified={"outright": [], "spread": [], "fly": []},
                unclassified=[], unit_guess="unknown",
                warnings=[f"FILE MISSING: {e}"],
            )
    return frames, reports
