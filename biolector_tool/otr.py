"""Oxygen uptake rate (OUR) from the dissolved-oxygen (DO) signal.

Model
-----
The manufacturer's datasheets give the maximum oxygen transfer rate OTR_max
(mmol/L/h) of each plate type as a function of shaking frequency and filling
volume (measured with the sulfite system, i.e. DO = 0 and an air-equilibrated
gas phase). Under other conditions the transfer rate scales with the driving
force:

    OTR(t) = OTR_max(rpm, V) * (DO_head - DO(t)) / DO_sat

where DO is on the BioLector scale in which air saturation reads
``do_sat`` (21 %, not 100 %), and ``DO_head`` is the DO value the headspace
would give at equilibrium (``do_sat`` for air; larger with O2 enrichment).
Dissolved oxygen is C(t) = C*_air * DO(t) / DO_sat, and the oxygen balance
gives the oxygen uptake rate

    OUR(t) = OTR(t) - dC/dt

Limitations: OTR_max comes from values digitised from the datasheet plots
(roughly +/- 1 mmol/L/h for the round well plate and +/- 1-2 for the
FlowerPlate) and from a model fluid that differs from real media, so OUR is an
estimate. Dilution/concentration of dissolved oxygen by feeding and
evaporation is ignored.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

PLATE_ROUND = "round"
PLATE_FLOWER = "flower"

PLATE_LABELS = {
    "Round well plate (48 well)": PLATE_ROUND,
    "FlowerPlate (48 well)": PLATE_FLOWER,
}

DEFAULT_DO_SATURATION = 21.0  # BioLector DO scale: air saturation = 21 %

# OTR_max [mmol/L/h] digitised from the manufacturer datasheets
# (Beckman Coulter, Gen2 Microfluidic Round Well Plate; FlowerPlate MTP).
# Structure: plate -> shaking frequency [rpm] -> filling volume [uL] -> OTR.
# Conditions: BioLector Pro, 3 mm shaking diameter, 25 degC, humidity off,
# aqueous sulfite oxidation system (0.5 M).
OTR_CHART: dict[str, dict[int, dict[int, float]]] = {
    PLATE_ROUND: {
        600: dict(zip(range(1500, 2401, 100), [8.1, 7.7, 7.3, 6.9, 6.6, 6.4, 6.1, 5.9, 5.6, 5.4])),
        700: dict(zip(range(1500, 2401, 100), [11.1, 10.6, 10.1, 9.5, 9.0, 8.7, 8.6, 8.1, 7.6, 7.3])),
        800: dict(zip(range(1500, 2301, 100), [14.0, 13.1, 12.6, 11.8, 11.2, 10.7, 10.2, 9.8, 9.3])),
        900: dict(zip(range(1500, 2101, 100), [20.1, 19.0, 17.5, 16.5, 15.9, 14.4, 13.3])),
        1000: dict(zip(range(1500, 1701, 100), [26.7, 24.7, 22.6])),
    },
    PLATE_FLOWER: {
        800: dict(zip(range(800, 1501, 100), [28.5, 26.6, 24.4, 22.0, 20.1, 19.8, 18.3, 17.6])),
        900: dict(zip(range(800, 1501, 100), [45.9, 43.3, 40.1, 37.7, 34.6, 32.9, 31.0, 29.3])),
        1000: dict(zip(range(800, 1501, 100), [53.6, 50.8, 45.9, 42.5, 39.1, 37.2, 37.5, 36.5])),
        1100: dict(zip(range(800, 1301, 100), [65.0, 60.6, 55.8, 50.0, 45.0, 48.3])),
        1200: dict(zip(range(800, 1201, 100), [75.2, 70.1, 64.8, 61.1, 57.3])),
        1300: dict(zip(range(800, 1201, 100), [83.1, 78.5, 74.7, 70.3, 68.1])),
        1400: dict(zip(range(800, 1001, 100), [93.5, 90.7, 88.0])),
        1500: {800: 112.2},
    },
}

VOLUME_TOLERANCE_UL = 25.0
RPM_TOLERANCE = 25.0  # shaker readings this close to the charted range count as its edge
# Bounds for the local log-log slope used to extrapolate OTR_max in volume.
EXTRAPOLATION_SLOPE_BOUNDS = (-1.5, 0.0)


def detect_plate(dataset) -> str:
    """Pick the plate type from the MetaData 'MTP Type' field."""
    mtp = str(dataset.metadata.get("MTP Type", "")).upper()
    return PLATE_FLOWER if "FLOWER" in mtp else PLATE_ROUND


def chart_range(plate: str) -> dict:
    table = OTR_CHART[plate]
    rpms = sorted(table)
    vols = sorted({v for row in table.values() for v in row})
    return {"rpm": (rpms[0], rpms[-1]), "volume": (vols[0], vols[-1])}


def otr_max(plate: str, rpm, volume_ul) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate OTR_max(rpm, volume) from the digitised chart.

    Returns (otr, in_chart). Bilinear interpolation (volume within each
    measured shaking frequency, then between frequencies). Shaking
    frequencies outside the charted range (beyond a small tolerance) give
    NaN. A volume outside what was measured at the neighbouring frequencies is
    extrapolated with the local power-law slope of the nearest measured points
    (OTR per litre falls with volume) and flagged with in_chart=False,
    because the chart does not cover that region.
    """
    rpm = np.atleast_1d(np.asarray(rpm, dtype=float))
    vol = np.atleast_1d(np.asarray(volume_ul, dtype=float))
    rpm, vol = np.broadcast_arrays(rpm, vol)
    table = OTR_CHART[plate]
    rpms = np.array(sorted(table), dtype=float)

    rows = []
    vmin = np.empty(len(rpms))
    vmax = np.empty(len(rpms))
    lo_b, hi_b = EXTRAPOLATION_SLOPE_BOUNDS
    for k, r in enumerate(rpms):
        vols = np.array(sorted(table[int(r)]), dtype=float)
        vals = np.array([table[int(r)][int(v)] for v in vols])
        row = np.interp(vol, vols, vals)  # clamps outside [vols[0], vols[-1]]
        if len(vols) >= 2:
            slope_lo = np.clip(np.log(vals[1] / vals[0]) / np.log(vols[1] / vols[0]), lo_b, hi_b)
            slope_hi = np.clip(np.log(vals[-1] / vals[-2]) / np.log(vols[-1] / vols[-2]), lo_b, hi_b)
        else:
            slope_lo = slope_hi = -1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            row = np.where(vol < vols[0], vals[0] * (vol / vols[0]) ** slope_lo, row)
            row = np.where(vol > vols[-1], vals[-1] * (vol / vols[-1]) ** slope_hi, row)
        rows.append(row)
        vmin[k], vmax[k] = vols[0], vols[-1]
    rows = np.vstack(rows)

    valid_rpm = (
        np.isfinite(rpm) & (rpm >= rpms[0] - RPM_TOLERANCE) & (rpm <= rpms[-1] + RPM_TOLERANCE) & np.isfinite(vol) & (vol > 0)
    )
    safe_rpm = np.clip(np.where(valid_rpm, rpm, rpms[0]), rpms[0], rpms[-1])
    hi = np.clip(np.searchsorted(rpms, safe_rpm, side="left"), 1, len(rpms) - 1) if len(rpms) > 1 else np.zeros(len(rpm), int)
    lo = np.maximum(hi - 1, 0)
    span = np.where(rpms[hi] > rpms[lo], rpms[hi] - rpms[lo], 1.0)
    frac = np.clip((safe_rpm - rpms[lo]) / span, 0.0, 1.0)
    idx = np.arange(len(rpm))
    otr = rows[lo, idx] + frac * (rows[hi, idx] - rows[lo, idx])

    tol = VOLUME_TOLERANCE_UL
    cover_hi = np.where(frac > 0, np.minimum(vmax[lo], vmax[hi]), vmax[lo])
    cover_lo = np.where(frac > 0, np.maximum(vmin[lo], vmin[hi]), vmin[lo])
    in_chart = valid_rpm & (vol <= cover_hi + tol) & (vol >= cover_lo - tol)
    otr = np.where(valid_rpm, otr, np.nan)
    return otr, in_chart


def oxygen_solubility_mmol_l(temp_c: float) -> float:
    """O2 concentration of air-saturated fresh water at 1 atm [mmol/L]
    (APHA/Standard Methods polynomial, valid ~0-40 degC)."""
    t = float(temp_c)
    mg_l = 14.652 - 0.41022 * t + 0.0079910 * t**2 - 0.000077774 * t**3
    return mg_l / 31.998


def interp_profile(profile, times: np.ndarray) -> np.ndarray:
    """Evaluate a scalar or a (time, value) profile at `times`."""
    times = np.asarray(times, dtype=float)
    if profile is None:
        return np.full(times.shape, np.nan)
    if np.isscalar(profile):
        return np.full(times.shape, float(profile))
    t, v = (np.asarray(x, dtype=float) for x in profile)
    ok = np.isfinite(t) & np.isfinite(v)
    if ok.sum() == 0:
        return np.full(times.shape, np.nan)
    order = np.argsort(t[ok])
    return np.interp(times, t[ok][order], v[ok][order])


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x) / 2.0))


def compute_our(
    do_df: pd.DataFrame,
    plate: str,
    t1: float,
    t2: float,
    *,
    wells: list[str] | None = None,
    do_sat: float = DEFAULT_DO_SATURATION,
    rpm_profile=None,
    volume_for_well: Callable[[str, np.ndarray], np.ndarray | None] | None = None,
    headspace_profile=None,
    c_sat_mmol_l: float = 0.25,
    smooth_points: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-well OTR/OUR curves and window summaries.

    do_df: long DataFrame already filtered to the DO metric (Well, Time_h, Value).
    rpm_profile / headspace_profile: scalar or (times, values). The headspace
    defaults to `do_sat` (air). volume_for_well(well, times) returns the
    filling volume in uL at those times.

    Returns (curves_df, results_df):
    - curves_df: Well, Time_h, DO, Rpm, Volume_uL, OTRmax, OTR, dCdt, OUR,
      InChart (one row per well/timepoint).
    - results_df: Well, MeanOUR, MaxOUR, TimeOfMax_h, CumulativeUptake
      (mmol/L, integral of OUR over the window), NPoints, PctOutsideChart,
      WindowStart_h, WindowEnd_h.
    """
    wells = wells or sorted(do_df["Well"].unique())
    headspace = do_sat if headspace_profile is None else headspace_profile
    curve_rows = []
    result_rows = []

    for well in wells:
        series = (
            do_df[do_df["Well"] == well][["Time_h", "Value"]]
            .dropna()
            .drop_duplicates("Time_h")
            .sort_values("Time_h")
        )
        if len(series) < 2:
            continue
        times = series["Time_h"].to_numpy(dtype=float)
        do_raw = series["Value"].to_numpy(dtype=float)
        n = max(int(smooth_points), 1)
        do = pd.Series(do_raw).rolling(n, center=True, min_periods=1).mean().to_numpy()

        rpm = interp_profile(rpm_profile, times)
        volume = volume_for_well(well, times) if volume_for_well else None
        if volume is None:
            volume = np.full(times.shape, np.nan)
        head = interp_profile(headspace, times)
        head = np.where(np.isfinite(head), head, do_sat)

        otr_cap, in_chart = otr_max(plate, rpm, volume)
        otr = otr_cap * (head - do) / do_sat
        dcdt = (c_sat_mmol_l / do_sat) * np.gradient(do, times)
        our = otr - dcdt

        curve = pd.DataFrame(
            {
                "Well": well,
                "Time_h": times,
                "DO": do,
                "Rpm": rpm,
                "Volume_uL": volume,
                "OTRmax": otr_cap,
                "OTR": otr,
                "dCdt": dcdt,
                "OUR": our,
                "InChart": in_chart,
            }
        )
        curve_rows.append(curve)

        window = (times >= t1) & (times <= t2) & np.isfinite(our)
        if window.sum() < 2:
            continue
        w_our, w_t = our[window], times[window]
        peak = int(np.argmax(w_our))
        result_rows.append(
            {
                "Well": well,
                "MeanOUR": float(np.mean(w_our)),
                "MaxOUR": float(w_our[peak]),
                "TimeOfMax_h": float(w_t[peak]),
                "CumulativeUptake": _trapezoid(w_our, w_t),
                "NPoints": int(window.sum()),
                "PctOutsideChart": float(100.0 * np.mean(~in_chart[window])),
                "WindowStart_h": t1,
                "WindowEnd_h": t2,
            }
        )

    curves_df = pd.concat(curve_rows, ignore_index=True) if curve_rows else pd.DataFrame()
    results_df = pd.DataFrame(result_rows)
    return curves_df, results_df


def normalize_our(
    curves_df: pd.DataFrame,
    results_df: pd.DataFrame,
    biomass_df: pd.DataFrame,
    *,
    per_cell: bool = False,
    minimum: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize each well's OUR using biomass interpolated within its measured range.

    Cell concentrations are in cells/mL; per-cell results are in pmol/cell/h.
    Other results retain the OUR units divided by the selected signal unit.
    """
    curves = curves_df.copy()
    results = results_df.copy()
    curves["Biomass"] = np.nan
    curves["NormalizedOUR"] = np.nan
    results["MeanNormalizedOUR"] = np.nan
    results["MaxNormalizedOUR"] = np.nan
    if curves.empty:
        return curves, results

    for well, indices in curves.groupby("Well").groups.items():
        series = biomass_df[biomass_df["Well"] == well][["Time_h", "Value"]].dropna()
        if series.empty:
            continue
        series = series[np.isfinite(series["Time_h"]) & np.isfinite(series["Value"])]
        series = series.drop_duplicates("Time_h").sort_values("Time_h")
        if series.empty:
            continue
        times = curves.loc[indices, "Time_h"].to_numpy(dtype=float)
        measured_times = series["Time_h"].to_numpy(dtype=float)
        values = np.interp(times, measured_times, series["Value"].to_numpy(dtype=float), left=np.nan, right=np.nan)
        valid = np.isfinite(values) & (values > minimum)
        our = curves.loc[indices, "OUR"].to_numpy(dtype=float)
        normalized = np.full(times.shape, np.nan)
        normalized[valid] = our[valid] / values[valid] * (1e6 if per_cell else 1.0)
        curves.loc[indices, "Biomass"] = values
        curves.loc[indices, "NormalizedOUR"] = normalized

    for idx, result in results.iterrows():
        well_curve = curves[curves["Well"] == result["Well"]]
        selected = well_curve[
            (well_curve["Time_h"] >= result["WindowStart_h"])
            & (well_curve["Time_h"] <= result["WindowEnd_h"])
            & np.isfinite(well_curve["NormalizedOUR"])
        ]["NormalizedOUR"]
        if len(selected) >= 2:
            results.loc[idx, "MeanNormalizedOUR"] = selected.mean()
            results.loc[idx, "MaxNormalizedOUR"] = selected.max()
    return curves, results


def aggregate_our_by_condition(results_df: pd.DataFrame, dataset) -> pd.DataFrame:
    """Mean +/- std of the per-well OUR results per replicate group (same
    reservoir-aware grouping as everywhere else in the app)."""
    from .processing import with_treatment

    if results_df.empty:
        return pd.DataFrame()
    df = with_treatment(results_df, dataset, legend_fields=("cultivation", "reservoir_a", "reservoir_b"))
    rows = []
    for (group_key, legend), g in df.groupby(["GroupKey", "Legend"], dropna=False):
        row = {"GroupKey": group_key, "Legend": legend, "N": len(g)}
        for col in ("MeanOUR", "MaxOUR", "CumulativeUptake"):
            row[f"{col}_mean"] = g[col].mean()
            row[f"{col}_std"] = g[col].std(ddof=1) if len(g) > 1 else 0.0
        if "MeanNormalizedOUR" in g:
            valid = g["MeanNormalizedOUR"].dropna()
            row["NormalizedN"] = len(valid)
            row["MeanNormalizedOUR_mean"] = valid.mean()
            row["MeanNormalizedOUR_std"] = valid.std(ddof=1) if len(valid) > 1 else (0.0 if len(valid) else np.nan)
            row["MaxNormalizedOUR_mean"] = g["MaxNormalizedOUR"].mean()
        row["PctOutsideChart"] = g["PctOutsideChart"].mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Legend").reset_index(drop=True)
