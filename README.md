# BioLector Viewer

Small desktop tool to visualize and analyze BioLector XT Excel exports, with
support for loading several experiments at once to compare them.

## Setup

```powershell
pip install -r requirements.txt
```

## Run

On Windows, double-click `BioLector Viewer.lnk` in the project folder. The
shortcut uses the `.venv` environment and must be recreated if the project
folder is moved.

Alternatively, run:

```powershell
python -m biolector_tool.app
```

Use "Add Excel file(s)..." to load one or more BioLector export `.xlsx`
files (same sheet layout as `Example data.xlsx`). Loaded experiments are
listed with checkboxes; only checked experiments are shown in the plots, so
you can toggle experiments in/out of a comparison.

## Features

- **Metadata**: per-experiment info, channel assignment (name/gain/calibration), plate layout.
- **Channels**: per-channel timeseries plots, filterable by condition name (from `LayoutData`).
- **Volumes**: timeseries of well volumes / feed volumes.
- **Offline Data**: bar chart or scatter (variable vs variable) plots of any offline measurement.
- **Process Data**: global (non well-specific) parameters like temperature, O2, CO2, shaker speed.
- **Growth Rate**: pick a biomass channel and a time window (drag on the plot or type the bounds),
  optionally correct the uncalibrated signal's offset (two-point calibration against offline OD, or
  simple baseline subtraction), and get the maximum specific growth rate (mu) per condition
  (mean +/- std across replicates). "Save to Excel..." writes the calibrated signal (new sheet) and
  the growth rate / doubling time / R² (new columns in OfflineData) back into the source file, after
  a confirmation prompt.
- **Oxygen Uptake**: estimates the oxygen uptake rate (OUR) per well from a dissolved-oxygen (DO)
  channel, analogous to the Growth Rate tab (window selection, per-condition table, save to Excel).
  Model: `OUR = OTR - dC/dt`, `OTR = OTRmax(plate, rpm, volume) * (DO_headspace - DO) / DO_sat`.
  `OTRmax` is interpolated from the manufacturer's datasheet charts (round well plate and
  FlowerPlate; digitised from plots, so ~±0.5-2 mmol/L/h uncertainty, measured at 25 °C with a sulfite
  system). Select the DO channel and plate type (auto-detected); volume and shaking frequency are
  taken from the recorded data (Volumes sheet / process variable) or fixed values. DO saturation
  defaults to **21 %** (air) and is configurable. Points outside the charted rpm/volume region are
  extrapolated and flagged in red and in a warning; rpm outside the chart gives no OTR.
  Fed-batch dilution and evaporation effects on DO are not modelled.
  Optionally select **OD**, **Cells/mL**, or **Backscatter** under "Normalize OUR by", then choose
  the matching biomass channel/metric or a previously saved calibrated signal sheet. The app
  divides each well's OUR by its own biomass signal, linearly interpolated only within that well's
  measured time range. Values at or below the user-set minimum (default zero) are excluded; use a
  suitable positive minimum to avoid unstable ratios near zero. Per-cell output is in pmol/cell/h
  and requires the selected signal to actually be cells/mL; OD and backscatter output remains
  volumetric OUR per signal unit. Raw backscatter is not cell count: its baseline, calibration,
  signal range and culture conditions affect interpretation. Normalized curves and per-well
  mean/max results can also be saved to Excel. Summaries require at least two valid points per well;
  "Normalized N" counts wells contributing to the normalized condition mean. The estimates inherit
  the limitations of OUR and the selected biomass measurement.
- **Statistics**: compares replicate groups on one offline variable. Shows a box plot with
  significance brackets, group summary (n, mean, sd, Shapiro-Wilk), omnibus tests (one-way ANOVA,
  Kruskal-Wallis) and pairwise post-hoc tests (Welch t-test, Mann-Whitney U with Holm / Bonferroni /
  Benjamini-Hochberg correction, Tukey HSD, Dunnett vs a control) with Hedges' g effect sizes.
  Wells are treated as independent replicates. Results can be exported to Excel.
- **Search**: all lists and drop-downs are searchable (type to filter; "Select all" / "Clear all"
  act on the visible entries).

Replicate wells sharing the same condition/treatment name are combined
(mean, with a shaded +/- 1 std ribbon for timeseries or error bars for
offline data) by default; this can be toggled off to inspect individual
wells. When more than one experiment is checked, legend entries are
prefixed with the experiment name so overlaid data stays distinguishable.
Use the **Plot title** field above any plot to set a custom title; clear it to
restore the automatic title. Custom titles stay in place when the plot is
refreshed and are included when saving the plot from its toolbar.
