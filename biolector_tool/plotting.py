"""Matplotlib figure builders for timeseries (with mean/std ribbons), offline
data and global process parameters. All functions accept a list of selected
experiments so data from several loaded files can be overlaid for
cross-experiment comparison.
"""

from __future__ import annotations

import itertools

import matplotlib.cm as cm
import numpy as np

from .processing import aggregate_offline, aggregate_timeseries, with_treatment

_COLOR_CYCLE = [cm.tab20(i / 20.0) for i in range(20)]


def _colors():
    return itertools.cycle(_COLOR_CYCLE)


def _apply_layout(fig, bottom: float = 0.18) -> None:
    """Fixed-margin layout instead of tight_layout(): tight_layout() measures
    real text extents on every redraw (expensive), which made replotting on
    every UI interaction noticeably slow with several experiments loaded."""
    fig.subplots_adjust(left=0.1, right=0.98, top=0.92, bottom=bottom, hspace=0.4)


def _legend_key(dataset_label: str, treatment: str, multi_dataset: bool) -> str:
    return f"{dataset_label} | {treatment}" if multi_dataset else treatment


def _channel_number_for_name(dataset, channel_name: str):
    for num, info in dataset.channels.items():
        if info.name == channel_name:
            return num
    return None


def _channel_dataframe(dataset, channel_name: str):
    """Resolve a selected 'channel' name to its long DataFrame - either a
    regular instrument channel or a derived signal sheet (e.g. a calibrated
    biomass curve written back by the Growth Rate tab). Public helper so the
    GUI can reuse the same resolution logic (e.g. for the Growth Rate tab's
    own channel selector)."""
    num = _channel_number_for_name(dataset, channel_name)
    if num is not None:
        return dataset.channel_data.get(num)
    return dataset.calibrated_data.get(channel_name)


resolve_channel_dataframe = _channel_dataframe


def available_channel_names(experiments) -> list[str]:
    names = {info.name for _, ds in experiments for info in ds.channels.values()}
    names.update(name for _, ds in experiments for name in ds.calibrated_data)
    return sorted(names)


def available_metrics(experiments, df_attr: str, channel_name: str | None = None) -> list[str]:
    metrics: set[str] = set()
    for _, ds in experiments:
        if df_attr == "channel_data":
            if channel_name is None:
                continue
            df = _channel_dataframe(ds, channel_name)
        else:
            df = getattr(ds, df_attr, None)
        if df is not None and not df.empty:
            metrics.update(df["Metric"].unique())
    return sorted(metrics)


def available_conditions(experiments) -> list[str]:
    """Full composite condition labels (cultivation + reservoirs when
    applicable) so replicate selection can distinguish wells that share a
    cultivation name but differ in feed reservoirs."""
    labels: set[str] = set()
    for _, ds in experiments:
        if ds.layout is None:
            continue
        for well in ds.layout.index:
            if ds.is_reservoir_well(well):
                continue
            labels.add(ds.condition_label(well))
    return sorted(labels)


LEGEND_FIELD_OPTIONS = [
    ("cultivation", "Cultivation condition"),
    ("reservoir_a", "Reservoir A condition"),
    ("reservoir_b", "Reservoir B condition"),
]


def draw_timeseries(
    fig,
    experiments: list[tuple[str, object]],
    metric: str,
    channel_name: str | None = None,
    df_attr: str = "channel_data",
    conditions: set[str] | None = None,
    aggregate: bool = True,
    y_label: str = "",
    legend_fields: tuple = ("cultivation",),
) -> None:
    """Populate `fig` with a timeseries plot (channel or volume data).

    experiments: list of (dataset_label, BioLectorDataset).
    df_attr: 'channel_data' (needs channel_name) or 'volumes'.
    Replicate wells are combined (mean +/- std ribbon) only when they share
    the same GroupKey, which on microfluidic plates also requires matching
    feed reservoir (A0X/B0X) conditions. legend_fields controls what text is
    shown, independently of how replicates are grouped.
    """
    fig.clf()
    ax = fig.add_subplot(111)
    colors = _colors()
    multi = len(experiments) > 1
    plotted = False

    for label, ds in experiments:
        if df_attr == "channel_data":
            df = _channel_dataframe(ds, channel_name)
        else:
            df = getattr(ds, df_attr, None)
        if df is None or df.empty:
            continue

        subset = df[df["Metric"] == metric]
        if subset.empty:
            continue
        subset = with_treatment(subset, ds, legend_fields)
        if conditions is not None:
            subset = subset[subset["ConditionLabel"].isin(conditions)]
        if subset.empty:
            continue

        if aggregate:
            agg = aggregate_timeseries(subset, group_cols=["GroupKey", "Legend", "Metric", "Time_h"])
            for group_key in sorted(agg["GroupKey"].unique(), key=str):
                g = agg[agg["GroupKey"] == group_key].sort_values("Time_h")
                color = next(colors)
                key = _legend_key(label, g["Legend"].iloc[0], multi)
                ax.plot(g["Time_h"], g["Mean"], color=color, label=key)
                ax.fill_between(
                    g["Time_h"], g["Mean"] - g["Std"], g["Mean"] + g["Std"], color=color, alpha=0.2
                )
                plotted = True
        else:
            for well in sorted(subset["Well"].unique()):
                g = subset[subset["Well"] == well].sort_values("Time_h")
                legend_text = g["Legend"].iloc[0]
                key = _legend_key(label, f"{legend_text} ({well})", multi)
                ax.plot(g["Time_h"], g["Value"], color=next(colors), label=key)
                plotted = True

    display_name = channel_name if df_attr == "channel_data" and channel_name else metric
    ax.set_xlabel("Time [h]")
    ax.set_ylabel(y_label or display_name)
    ax.set_title(display_name)
    if plotted:
        ax.legend(fontsize="small", loc="best")
    else:
        ax.text(0.5, 0.5, "No data for current selection", ha="center", va="center", transform=ax.transAxes)
    _apply_layout(fig)


def draw_offline_bars(
    fig,
    experiments: list[tuple[str, object]],
    metrics: list[str],
    conditions: set[str] | None = None,
    aggregate: bool = True,
    legend_fields: tuple = ("cultivation",),
    ylim: tuple[float, float] | None = None,
    style: str = "dot",
) -> None:
    """Compare one or more offline variables (each an independent metric, e.g.
    'OD_start', 'OD_end', 'Backscatter_end') per condition.

    style: 'dot' (mean +/- std error bars), 'bar' (bars with error bars,
    y-axis forced to start at 0), or 'violin' (full replicate distribution
    per condition - always uses the raw per-well values, ignoring the
    `aggregate` toggle, since a violin needs more than a mean/std summary).
    `ylim` lets you override autoscaling with explicit bounds (dot/violin
    don't force 0 as the bottom, unlike a traditional bar chart).
    """
    fig.clf()
    ax = fig.add_subplot(111)
    multi = len(experiments) > 1
    colors = _colors()
    points = []  # (x_label, metric, mean, std) - used for dot/bar
    raw_groups: dict[tuple[str, str], list[float]] = {}  # (x_label, metric) -> values - used for violin

    for label, ds in experiments:
        df = ds.offline
        if df is None or df.empty:
            continue
        subset = df[df["Metric"].isin(metrics)]
        if subset.empty:
            continue
        subset = with_treatment(subset, ds, legend_fields)
        if conditions is not None:
            subset = subset[subset["ConditionLabel"].isin(conditions)]
        if subset.empty:
            continue

        for _, row in subset.iterrows():
            x = _legend_key(label, row["Legend"], multi)
            raw_groups.setdefault((x, row["Metric"]), []).append(row["Value"])

        if aggregate:
            agg = aggregate_offline(subset, group_cols=["GroupKey", "Legend", "Metric"])
            for _, row in agg.iterrows():
                x = _legend_key(label, row["Legend"], multi)
                points.append((x, row["Metric"], row["Mean"], row["Std"]))
        else:
            for _, row in subset.iterrows():
                x = _legend_key(label, f"{row['Legend']} ({row['Well']})", multi)
                points.append((x, row["Metric"], row["Value"], 0.0))

    if not points:
        ax.text(0.5, 0.5, "No data for current selection", ha="center", va="center", transform=ax.transAxes)
        _apply_layout(fig, bottom=0.3)
        return

    x_labels = sorted({p[0] for p in points})
    metric_order = [m for m in metrics if m in {p[1] for p in points}]
    metric_colors = {m: next(colors) for m in metric_order}
    offsets = np.linspace(-0.15, 0.15, len(metric_order)) if len(metric_order) > 1 else [0.0]
    positions = {x: i for i, x in enumerate(x_labels)}

    if style == "violin":
        for mi, metric in enumerate(metric_order):
            single_xs, single_ys = [], []
            for x in x_labels:
                values = raw_groups.get((x, metric), [])
                pos = positions[x] + offsets[mi]
                if len(values) >= 2:
                    parts = ax.violinplot([values], positions=[pos], widths=0.6 / max(len(metric_order), 1),
                                          showmeans=True, showextrema=True)
                    for body in parts["bodies"]:
                        body.set_facecolor(metric_colors[metric])
                        body.set_alpha(0.6)
                    for key in ("cmeans", "cmaxes", "cmins", "cbars"):
                        if key in parts:
                            parts[key].set_color(metric_colors[metric])
                elif values:
                    single_xs.append(pos)
                    single_ys.append(values[0])
            if single_xs:
                ax.scatter(single_xs, single_ys, color=metric_colors[metric], zorder=3)
            ax.scatter([], [], color=metric_colors[metric], label=metric)  # legend proxy
    elif style == "bar":
        width = 0.8 / max(len(metric_order), 1)
        for mi, metric in enumerate(metric_order):
            xs, ys, errs = [], [], []
            for x, m, mean, std in points:
                if m != metric:
                    continue
                xs.append(positions[x] + mi * width - 0.4 + width / 2)
                ys.append(mean)
                errs.append(std)
            ax.bar(xs, ys, width=width, yerr=errs, label=metric, color=metric_colors[metric], capsize=3)
    else:
        for mi, metric in enumerate(metric_order):
            xs, ys, errs = [], [], []
            for x, m, mean, std in points:
                if m != metric:
                    continue
                xs.append(positions[x] + offsets[mi])
                ys.append(mean)
                errs.append(std)
            ax.errorbar(
                xs, ys, yerr=errs, fmt="o", color=metric_colors[metric], label=metric, capsize=4, markersize=6
            )

    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_ylabel("Value")
    ax.set_title(" / ".join(metric_order))
    ax.legend(fontsize="small")
    if ylim is not None:
        ax.set_ylim(*ylim)
    _apply_layout(fig, bottom=0.3)


def draw_offline_scatter(
    fig,
    experiments: list[tuple[str, object]],
    metric_x: str,
    metric_y: str,
    conditions: set[str] | None = None,
    aggregate: bool = True,
    legend_fields: tuple = ("cultivation",),
) -> None:
    """Scatter plot of one offline variable against another (e.g. OD_start vs
    OD_end), one point per condition (mean +/- std error bars) or per well."""
    fig.clf()
    ax = fig.add_subplot(111)
    multi = len(experiments) > 1
    colors = _colors()
    plotted = False

    for label, ds in experiments:
        df = ds.offline
        if df is None or df.empty:
            continue
        sub_x = df[df["Metric"] == metric_x]
        sub_y = df[df["Metric"] == metric_y]
        if sub_x.empty or sub_y.empty:
            continue
        sub_x = with_treatment(sub_x, ds, legend_fields)
        sub_y = with_treatment(sub_y, ds, legend_fields)
        if conditions is not None:
            sub_x = sub_x[sub_x["ConditionLabel"].isin(conditions)]
            sub_y = sub_y[sub_y["ConditionLabel"].isin(conditions)]
        if sub_x.empty or sub_y.empty:
            continue

        if aggregate:
            agg_x = aggregate_offline(sub_x, group_cols=["GroupKey", "Legend"])
            agg_y = aggregate_offline(sub_y, group_cols=["GroupKey", "Legend"])
            merged = agg_x.merge(agg_y, on=["GroupKey", "Legend"], suffixes=("_x", "_y"))
            for _, row in merged.iterrows():
                color = next(colors)
                key = _legend_key(label, row["Legend"], multi)
                ax.errorbar(
                    row["Mean_x"],
                    row["Mean_y"],
                    xerr=row["Std_x"],
                    yerr=row["Std_y"],
                    fmt="o",
                    color=color,
                    capsize=3,
                    label=key,
                )
                plotted = True
        else:
            merged = sub_x.merge(sub_y, on="Well", suffixes=("_x", "_y"))
            for _, row in merged.iterrows():
                key = _legend_key(label, f"{row['Legend_x']} ({row['Well']})", multi)
                ax.scatter(row["Value_x"], row["Value_y"], color=next(colors), label=key)
                plotted = True

    ax.set_xlabel(metric_x)
    ax.set_ylabel(metric_y)
    ax.set_title(f"{metric_y} vs {metric_x}")
    if plotted:
        ax.legend(fontsize="small", loc="best")
    else:
        ax.text(0.5, 0.5, "No data for current selection", ha="center", va="center", transform=ax.transAxes)
    _apply_layout(fig)


def draw_process(fig, experiments: list[tuple[str, object]], parameters: list[str]) -> None:
    fig.clf()
    n = max(len(parameters), 1)
    axes = fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0]
    colors = _colors()
    dataset_colors = {label: next(colors) for label, _ in experiments}

    for i, param in enumerate(parameters):
        ax = axes[i]
        for label, ds in experiments:
            df = ds.process_data
            if df is None or df.empty or param not in df.columns:
                continue
            ax.plot(df["Time_h"], df[param], color=dataset_colors[label], label=label)
        ax.set_ylabel(param)
        if i == 0 and len(experiments) > 1:
            ax.legend(fontsize="small")
    axes[-1].set_xlabel("Time [h]")
    fig.suptitle("Process Data")
    _apply_layout(fig)


def draw_growth_preview(
    fig,
    curves_df,
    results_df,
    dataset,
    t1: float,
    t2: float,
    conditions: set[str] | None = None,
    legend_fields: tuple = ("cultivation",),
    volume_corrected: bool = False,
) -> None:
    """Diagnostic plot for choosing the exponential-growth window: ln(fit
    value) vs time per well, colored by condition, with the chosen window
    shaded and (once computed) each well's fitted regression line overlaid in
    the window. Uses FitValue (==CalibratedValue, or CalibratedValue*volume
    when fed-batch dilution correction is enabled) since that's what's
    actually regressed."""
    fig.clf()
    ax = fig.add_subplot(111)
    ax.axvspan(t1, t2, color="grey", alpha=0.15, label="_window")

    if curves_df is None or curves_df.empty:
        ax.text(0.5, 0.5, "No data - pick a channel/metric", ha="center", va="center", transform=ax.transAxes)
        _apply_layout(fig)
        return

    wells = sorted(curves_df["Well"].unique())
    if conditions is not None:
        wells = [w for w in wells if dataset.condition_label(w) in conditions]

    colors = _colors()
    color_for_label: dict[str, tuple] = {}
    seen_labels: set[str] = set()
    fits_by_well = {}
    if results_df is not None and not results_df.empty:
        fits_by_well = {row["Well"]: row for _, row in results_df.iterrows()}

    for well in wells:
        g = curves_df[curves_df["Well"] == well].sort_values("Time_h")
        mask = g["FitValue"] > 0
        if not mask.any():
            continue
        label_text = dataset.legend_label(well, legend_fields)
        color = color_for_label.setdefault(label_text, next(colors))
        show_label = label_text not in seen_labels
        seen_labels.add(label_text)
        ax.plot(
            g.loc[mask, "Time_h"],
            np.log(g.loc[mask, "FitValue"]),
            color=color,
            alpha=0.7,
            linewidth=1,
            label=label_text if show_label else None,
        )
        fit = fits_by_well.get(well)
        if fit is not None:
            t_line = np.array([t1, t2])
            ax.plot(t_line, fit["Mu"] * t_line + fit["Intercept"], color=color, linestyle="--", linewidth=2)

    ax.set_xlabel("Time [h]")
    ax.set_ylabel("ln(signal x volume)" if volume_corrected else "ln(calibrated signal)")
    ax.set_title("Growth rate window preview")
    if seen_labels:
        ax.legend(fontsize="small", loc="best")
    _apply_layout(fig)


def draw_our_preview(
    fig,
    curves_df,
    dataset,
    t1: float,
    t2: float,
    do_sat: float,
    conditions: set[str] | None = None,
    legend_fields: tuple = ("cultivation",),
    normalized_label: str | None = None,
) -> None:
    """Two stacked panels: smoothed DO (with the saturation line) and the
    derived OUR per well. Points whose (rpm, volume) lies outside the
    manufacturer chart are drawn dotted so unreliable stretches are visible."""
    fig.clf()
    axes = fig.subplots(3 if normalized_label else 2, 1, sharex=True)
    ax_do, ax_our = axes[:2]
    ax_normalized = axes[2] if normalized_label else None
    for ax in axes:
        ax.axvspan(t1, t2, color="grey", alpha=0.15, label="_window")

    if curves_df is None or curves_df.empty:
        ax_do.text(0.5, 0.5, "No data - pick a DO channel/metric", ha="center", va="center", transform=ax_do.transAxes)
        _apply_layout(fig)
        return

    wells = sorted(curves_df["Well"].unique())
    if conditions is not None:
        wells = [w for w in wells if dataset.condition_label(w) in conditions]

    colors = _colors()
    color_for_label: dict[str, tuple] = {}
    seen: set[str] = set()
    for well in wells:
        g = curves_df[curves_df["Well"] == well].sort_values("Time_h")
        label_text = dataset.legend_label(well, legend_fields)
        color = color_for_label.setdefault(label_text, next(colors))
        label = label_text if label_text not in seen else None
        seen.add(label_text)
        ax_do.plot(g["Time_h"], g["DO"], color=color, alpha=0.7, linewidth=1, label=label)
        ax_our.plot(g["Time_h"], g["OUR"], color=color, alpha=0.7, linewidth=1, label="_nolegend_")
        outside = g[~g["InChart"]]
        if not outside.empty:
            ax_our.plot(outside["Time_h"], outside["OUR"], ".", color="red", markersize=1.5, label="_nolegend_")
        if ax_normalized is not None:
            ax_normalized.plot(g["Time_h"], g["NormalizedOUR"], color=color, alpha=0.7, linewidth=1)
            ax_normalized.plot(outside["Time_h"], outside["NormalizedOUR"], ".", color="red", markersize=1.5)

    ax_do.axhline(do_sat, color="black", linestyle=":", linewidth=1)
    ax_do.set_ylabel("DO [%]")
    ax_our.axhline(0, color="black", linewidth=0.6)
    ax_our.set_ylabel("OUR [mmol/L/h]")
    if ax_normalized is not None:
        ax_normalized.axhline(0, color="black", linewidth=0.6)
        ax_normalized.set_ylabel(normalized_label)
        ax_normalized.set_xlabel("Time [h]")
    else:
        ax_our.set_xlabel("Time [h]")
    ax_do.set_title("Oxygen uptake rate (red dots: outside OTR chart range)")
    if seen:
        ax_do.legend(fontsize="small", loc="best")
    _apply_layout(fig)


def draw_stats_plot(fig, samples: dict[str, np.ndarray], pairs: list[tuple[str, str, str]], ylabel: str, max_brackets: int = 12) -> None:
    """Box plot with the individual wells overlaid. `pairs` holds (group_a,
    group_b, label) for significance brackets; only the first `max_brackets`
    are drawn to keep the figure readable."""
    fig.clf()
    ax = fig.add_subplot(111)
    names = list(samples)
    if not names:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        _apply_layout(fig)
        return
    data = [samples[n] for n in names]
    ax.boxplot(data, positions=range(len(names)), widths=0.5, showfliers=False)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data):
        ax.plot(i + rng.uniform(-0.12, 0.12, len(vals)), vals, "o", color="tab:blue", alpha=0.7, markersize=4)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel(ylabel)

    top = max((np.nanmax(v) for v in data if len(v)), default=0.0)
    bottom = min((np.nanmin(v) for v in data if len(v)), default=0.0)
    span = (top - bottom) or 1.0
    step = span * 0.08
    y = top + step * 0.5
    pos = {n: i for i, n in enumerate(names)}
    drawn = sorted(
        (p for p in pairs if p[2] != "ns" and p[0] in pos and p[1] in pos),
        key=lambda p: abs(pos[p[0]] - pos[p[1]]),
    )[:max_brackets]
    for a, b, text in drawn:
        x1, x2 = sorted((pos[a], pos[b]))
        ax.plot([x1, x1, x2, x2], [y, y + step * 0.3, y + step * 0.3, y], color="black", linewidth=1)
        ax.text((x1 + x2) / 2, y + step * 0.3, text, ha="center", va="bottom", fontsize=9)
        y += step * 1.1
    ax.set_ylim(bottom - span * 0.05, max(y + step, top + span * 0.1))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.3)
