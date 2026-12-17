"""Aggregation helpers: attach treatment names and combine replicate wells."""

from __future__ import annotations

import pandas as pd


def with_treatment(df: pd.DataFrame, dataset, legend_fields: tuple = ("cultivation",)) -> pd.DataFrame:
    """Join a long-format Well-keyed DataFrame with condition/grouping info.

    Adds:
    - Treatment: the well's own (cultivation) condition name.
    - ConditionLabel: the full, non-configurable condition (cultivation +
      reservoirs when applicable) used to enumerate/filter exact treatments.
    - GroupKey: the replicate-grouping key. For microfluidic plates this
      includes the well's feed reservoirs (A0X/B0X), so replicates are only
      combined when the well and its reservoirs share the same condition.
    - Legend: the user-selected display label (may differ from GroupKey).
    """
    if df.empty:
        return df
    out = df.copy()
    # Compute once per distinct well (not per row) - these wells' derived info
    # is expensive-ish per call (string ops + index lookups) and a channel's
    # timeseries can have tens of thousands of rows for a handful of wells.
    unique_wells = out["Well"].unique()
    treatment_map = {w: dataset.treatment_for_well(w) for w in unique_wells}
    condition_map = {w: dataset.condition_label(w) for w in unique_wells}
    group_map = {w: dataset.grouping_key(w) for w in unique_wells}
    legend_map = {w: dataset.legend_label(w, legend_fields) for w in unique_wells}
    out["Treatment"] = out["Well"].map(treatment_map)
    out["ConditionLabel"] = out["Well"].map(condition_map)
    out["GroupKey"] = out["Well"].map(group_map)
    out["Legend"] = out["Well"].map(legend_map)
    return out


def aggregate_timeseries(df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    """Combine replicate wells sharing the same treatment at each timepoint.

    Returns one row per (group_cols, Time_h) with Mean, Std (ddof=0 when a
    single replicate) and N (replicate count), ready for a ribbon plot.
    """
    if df.empty:
        return df
    group_cols = group_cols or ["GroupKey", "Legend", "Metric", "Time_h"]
    grouped = df.groupby(group_cols, dropna=False)["Value"]
    agg = grouped.agg(Mean="mean", Std="std", N="count").reset_index()
    agg["Std"] = agg["Std"].fillna(0.0)
    return agg.sort_values([c for c in group_cols if c != "Time_h"] + ["Time_h"])


def aggregate_offline(df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    """Combine replicate wells for single-value (non-timeseries) offline data."""
    if df.empty:
        return df
    group_cols = group_cols or ["GroupKey", "Legend", "Metric", "Stage"]
    grouped = df.groupby(group_cols, dropna=False)["Value"]
    agg = grouped.agg(Mean="mean", Std="std", N="count").reset_index()
    agg["Std"] = agg["Std"].fillna(0.0)
    return agg
