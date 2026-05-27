"""
data_cleaning.py
----------------
Alignment, derivation of spreads/flies when missing, and unit conversion.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


JoinMode = Literal["inner", "left", "ffill"]


# ---------------------------------------------------------------------------
# Spread / fly derivation when only outrights are provided
# ---------------------------------------------------------------------------
def derive_spreads(outrights: pd.DataFrame, prefix: str = "Spread") -> pd.DataFrame:
    """spread_i = contract_i - contract_{i+1}.

    `outrights` columns are assumed to be ordered front-to-back.
    Returns a frame with len(outrights.columns)-1 columns named
    f"{prefix}_1", f"{prefix}_2", ...
    """
    cols = list(outrights.columns)
    if len(cols) < 2:
        return pd.DataFrame(index=outrights.index)
    data = {}
    for i in range(len(cols) - 1):
        data[f"{prefix}_{i+1}"] = outrights[cols[i]] - outrights[cols[i + 1]]
    return pd.DataFrame(data, index=outrights.index)


def derive_flies(outrights: pd.DataFrame, prefix: str = "Fly") -> pd.DataFrame:
    """fly_i = contract_i - 2*contract_{i+1} + contract_{i+2}."""
    cols = list(outrights.columns)
    if len(cols) < 3:
        return pd.DataFrame(index=outrights.index)
    data = {}
    for i in range(len(cols) - 2):
        data[f"{prefix}_{i+1}"] = (
            outrights[cols[i]]
            - 2.0 * outrights[cols[i + 1]]
            + outrights[cols[i + 2]]
        )
    return pd.DataFrame(data, index=outrights.index)


# ---------------------------------------------------------------------------
# Unit conversion to bps. Convention: futures price differences ARE in
# percentage-points already, so multiplying by 100 yields bps. A spread of
# 0.26 in price-space = 26 bps.
# ---------------------------------------------------------------------------
def to_bps(df: pd.DataFrame, multiplier: float = 100.0) -> pd.DataFrame:
    return df.astype(float) * multiplier


# ---------------------------------------------------------------------------
# Multi-source alignment
# ---------------------------------------------------------------------------
def align(
    frames: dict[str, pd.DataFrame],
    how: JoinMode = "inner",
    ffill_levels: bool = False,
) -> pd.DataFrame:
    """Join arbitrarily many wide frames on their date index.

    Column names are prefixed with the source key (e.g. ``saron::3MS_1``) so
    the rest of the pipeline can recover provenance from the column name alone.
    """
    if not frames:
        return pd.DataFrame()

    renamed: list[pd.DataFrame] = []
    for k, df in frames.items():
        if df is None or df.empty:
            continue
        renamed.append(df.rename(columns=lambda c, k=k: f"{k}::{c}"))

    if not renamed:
        return pd.DataFrame()

    if how == "inner":
        out = renamed[0].join(renamed[1:], how="inner")
    elif how in ("left", "ffill"):
        out = renamed[0].join(renamed[1:], how="left")
        if how == "ffill" and ffill_levels:
            out = out.ffill()
    else:
        raise ValueError(f"Unknown join mode: {how}")

    out = out.sort_index()
    return out


def split_classified(
    aligned: pd.DataFrame,
    source: str,
    report_classified: dict[str, list[str]],
) -> dict[str, pd.DataFrame]:
    """Pull the outright / spread / fly blocks for one source out of the
    aligned frame using the prefix convention."""
    blocks = {}
    for kind in ("outright", "spread", "fly"):
        cols = [f"{source}::{c}" for c in report_classified.get(kind, [])
                if f"{source}::{c}" in aligned.columns]
        sub = aligned[cols].copy() if cols else pd.DataFrame(index=aligned.index)
        # strip prefix for display
        sub.columns = [c.split("::", 1)[1] for c in sub.columns]
        blocks[kind] = sub
    return blocks
