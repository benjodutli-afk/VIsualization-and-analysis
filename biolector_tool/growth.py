"""Growth-rate computation: optional offset/calibration correction for the
(uncalibrated) biomass signal, followed by a linear fit of ln(signal) vs time
within a user-chosen exponential-phase window.

Growth rate (mu) is the slope of that fit; since X(t) = X0 * exp(mu*t), an
additive offset in the raw signal bends the log-curve and biases mu, while a
pure scale factor does not change the slope at all. That's why removing the
offset (via two-point calibration or simple baseline subtraction) matters
for mu, even though it also happens to be useful to get an absolute OD
estimate.

Fed-batch volume correction: on microfluidic (MF32) plates, wells are fed
during cultivation, so the culture volume V(t) isn't constant - biomass
CONCENTRATION growth is then diluted by the increasing volume. The correct
growth rate is mu = d ln(X*V)/dt = d ln(X)/dt + d ln(V)/dt (X*V being total
biomass, which is what actually grows exponentially), so we fit ln(X*V) vs
time instead of ln(X) vs time when a volume curve is supplied. For batch
mode (V constant) this reduces back to the plain ln(X) fit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CALIBRATION_NONE = "none"
CALIBRATION_OFFSET = "offset"
CALIBRATION_TWO_POINT = "two_point"


def interpolate_volume(times: np.ndarray, volume_times: np.ndarray, volume_values: np.ndarray) -> np.ndarray | None:
    """Interpolate a well's volume curve onto `times` (handles the volume
    sheet having slightly different cycle timestamps than the channel data).
    Returns None if there are too few volume points to interpolate from."""
    if len(volume_times) < 2:
        return None
    return np.interp(times, volume_times, volume_values)


def two_point_calibration(raw_values: np.ndarray, od_start: float, od_end: float, n_edge: int = 3):
    """Fit calibrated = a*raw + b from the mean of the first/last n_edge raw
    points paired with the offline OD_start/OD_end measurements.
    Returns (a, b) or None if it cannot be solved (e.g. no signal change)."""
    n = max(1, min(n_edge, len(raw_values) // 2 or 1))
    raw_start = float(np.mean(raw_values[:n]))
    raw_end = float(np.mean(raw_values[-n:]))
    if raw_end == raw_start:
        return None
    a = (od_end - od_start) / (raw_end - raw_start)
    b = od_start - a * raw_start
    return a, b


def offset_subtract(raw_values: np.ndarray, n_edge: int = 3) -> np.ndarray:
    """Remove an additive baseline estimated from the mean of the first
    n_edge points (the signal before growth has started)."""
    n = max(1, min(n_edge, len(raw_values)))
    baseline = float(np.mean(raw_values[:n]))
    return raw_values - baseline


def fit_growth_rate(time_h: np.ndarray, signal: np.ndarray, t1: float, t2: float) -> dict | None:
    """Linear regression of ln(signal) vs time restricted to [t1, t2].
    Returns None if fewer than 2 valid (positive-signal) points fall in the window."""
    time_h = np.asarray(time_h, dtype=float)
    signal = np.asarray(signal, dtype=float)
    mask = (time_h >= t1) & (time_h <= t2) & (signal > 0)
    if mask.sum() < 2:
        return None
    t = time_h[mask]
    y = np.log(signal[mask])
    mu, intercept = np.polyfit(t, y, 1)
    pred = mu * t + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    doubling_time_h = float(np.log(2) / mu) if mu > 0 else float("nan")
    return {
        "Mu": float(mu),
        "Intercept": float(intercept),
        "R2": r2,
        "DoublingTime_h": doubling_time_h,
        "NPoints": int(mask.sum()),
    }


def compute_growth_rates(
    channel_metric_df: pd.DataFrame,
    offline_df: pd.DataFrame | None,
    t1: float,
    t2: float,
    calibration: str,
    offline_start_metric: str | None = None,
    offline_end_metric: str | None = None,
    wells: list[str] | None = None,
    volume_df: pd.DataFrame | None = None,
    volume_metric: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-well calibrated curves and growth-rate fit results.

    channel_metric_df: long DataFrame already filtered to one channel+metric
    (columns Well, Time_h, Value).

    volume_df/volume_metric: when given (long DataFrame with Well, Time_h,
    Metric, Value, e.g. dataset.volumes filtered to 'TotalWellVolume'), the
    growth-rate fit uses ln(signal*volume) instead of ln(signal) to correct
    for fed-batch dilution - see module docstring. The calibrated curve
    written to Excel (CalibratedValue) is unaffected; only the fit uses the
    volume-corrected value (FitValue).

    Returns (curves_df, results_df):
    - curves_df: Well, Time_h, RawValue, CalibratedValue, FitValue - one row
      per well/cycle (FitValue == CalibratedValue when no volume correction
      is applied).
    - results_df: Well, A, B, Mu, Intercept, R2, DoublingTime_h, NPoints,
      WindowStart_h, WindowEnd_h, Calibration, VolumeCorrected - one row per
      well that could be fit.
    """
    wells = wells or sorted(channel_metric_df["Well"].unique())
    curve_rows = []
    result_rows = []

    for well in wells:
        series = (
            channel_metric_df[channel_metric_df["Well"] == well][["Time_h", "Value"]]
            .dropna()
            .sort_values("Time_h")
        )
        if series.empty:
            continue
        times = series["Time_h"].to_numpy()
        raw_values = series["Value"].to_numpy(dtype=float)

        a = b = None
        if calibration == CALIBRATION_TWO_POINT:
            if offline_df is None or offline_df.empty or not offline_start_metric or not offline_end_metric:
                continue
            start_row = offline_df[(offline_df["Well"] == well) & (offline_df["Metric"] == offline_start_metric)]
            end_row = offline_df[(offline_df["Well"] == well) & (offline_df["Metric"] == offline_end_metric)]
            if start_row.empty or end_row.empty:
                continue
            calib = two_point_calibration(raw_values, float(start_row["Value"].iloc[0]), float(end_row["Value"].iloc[0]))
            if calib is None:
                continue
            a, b = calib
            calibrated = a * raw_values + b
        elif calibration == CALIBRATION_OFFSET:
            calibrated = offset_subtract(raw_values)
        else:
            calibrated = raw_values

        volume_corrected = False
        fit_values = calibrated
        if volume_df is not None and not volume_df.empty and volume_metric:
            vol_series = (
                volume_df[(volume_df["Well"] == well) & (volume_df["Metric"] == volume_metric)][["Time_h", "Value"]]
                .dropna()
                .sort_values("Time_h")
            )
            if not vol_series.empty:
                interpolated = interpolate_volume(times, vol_series["Time_h"].to_numpy(), vol_series["Value"].to_numpy())
                if interpolated is not None:
                    fit_values = calibrated * interpolated
                    volume_corrected = True

        for t, raw_v, cal_v, fit_v in zip(times, raw_values, calibrated, fit_values):
            curve_rows.append(
                {"Well": well, "Time_h": t, "RawValue": raw_v, "CalibratedValue": cal_v, "FitValue": fit_v}
            )

        fit = fit_growth_rate(times, fit_values, t1, t2)
        if fit is None:
            continue
        result_rows.append(
            {
                "Well": well,
                "A": a,
                "B": b,
                "Calibration": calibration,
                "VolumeCorrected": volume_corrected,
                "WindowStart_h": t1,
                "WindowEnd_h": t2,
                **fit,
            }
        )

    curves_df = pd.DataFrame(curve_rows)
    results_df = pd.DataFrame(result_rows)
    return curves_df, results_df


def aggregate_results_by_condition(results_df: pd.DataFrame, dataset) -> pd.DataFrame:
    """Combine replicate wells' Mu/R2 (mean +/- std) per condition, reusing the
    same reservoir-aware replicate grouping used throughout the app."""
    from .processing import aggregate_offline, with_treatment

    if results_df.empty:
        return pd.DataFrame()

    melted = pd.concat(
        [
            results_df[["Well", "Mu"]].rename(columns={"Mu": "Value"}).assign(Metric="Mu"),
            results_df[["Well", "R2"]].rename(columns={"R2": "Value"}).assign(Metric="R2"),
        ],
        ignore_index=True,
    )
    melted = with_treatment(melted, dataset, legend_fields=("cultivation", "reservoir_a", "reservoir_b"))
    agg = aggregate_offline(melted, group_cols=["GroupKey", "Legend", "Metric"])

    mu = agg[agg["Metric"] == "Mu"].set_index(["GroupKey", "Legend"])
    r2 = agg[agg["Metric"] == "R2"].set_index(["GroupKey", "Legend"])
    out = mu[["Mean", "Std", "N"]].rename(columns={"Mean": "Mu_mean", "Std": "Mu_std"})
    out["R2_mean"] = r2["Mean"]
    out["DoublingTime_h"] = out["Mu_mean"].apply(lambda m: np.log(2) / m if m > 0 else float("nan"))
    return out.reset_index().sort_values("Legend")
