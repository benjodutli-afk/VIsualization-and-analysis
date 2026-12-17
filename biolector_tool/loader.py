"""Parsing of BioLector XT export Excel files into tidy pandas DataFrames.

The BioLector export has a fixed sheet layout:
- MetaData: key/value pairs, including per-channel name/gain/calibration.
- LayoutData: well -> start/max volume + free-text description (treatment).
- ProcessData: global (non well-specific) timeseries (temperature, O2, ...).
- Channel1..Channel6: per-well timeseries for one measurement channel each.
  Column headers are either bare well ids (e.g. "A01") or "<Metric>_<Well>"
  (e.g. "Ch4_cal_A01"), depending on whether raw/calibrated variants exist.
- Volumes: per-well timeseries of volumes/feeds, columns "<Metric>_<Well>".
- OfflineData: one row per well; every non-'Well' column (e.g. "OD_start",
  "OD_end", "Backscatter_start") is its own independent variable/metric.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import openpyxl
import pandas as pd

WELL_RE = re.compile(r"^[A-H](0?[1-9]|1[0-9]|2[0-4])$")
METRIC_WELL_RE = re.compile(r"^(.*)_([A-H](?:0?[1-9]|1[0-9]|2[0-4]))$")
CHANNEL_SHEET_RE = re.compile(r"^Channel(\d+)$")


def _clean_text(value) -> str:
    """Strip Excel's mangled carriage-return artefacts and extra whitespace."""
    if value is None:
        return ""
    text = str(value)
    text = text.replace("_x000D_", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _norm_time_col(name: str) -> bool:
    return str(name).strip().lower().replace(" ", "") in {"time[h]", "time", "time_h"}


def detect_plate_mode(mtp_type: object) -> tuple[str, frozenset]:
    """Infer plate mode from the MetaData 'MTP Type' field.

    'MF32' -> microfluidic: rows A/B are feed reservoirs, rows C-F are the 32
    cultivation wells. '48' -> batch mode: all 48 wells (A-F) are cultivation
    wells, no reservoirs.
    """
    text = str(mtp_type or "").upper()
    if "MF32" in text:
        return "microfluidic", frozenset({"A", "B"})
    if "48" in text:
        return "batch", frozenset()
    return "unknown", frozenset()


@dataclass
class ChannelInfo:
    number: int
    name: str
    gain: object = None
    calibration: object = None


@dataclass
class BioLectorDataset:
    metadata: dict = field(default_factory=dict)
    channels: dict = field(default_factory=dict)  # channel number -> ChannelInfo
    layout: pd.DataFrame = None  # index=Well
    process_data: pd.DataFrame = None  # wide, columns=Cycle,Time_h,<params>
    channel_data: dict = field(default_factory=dict)  # channel number -> long DataFrame
    volumes: pd.DataFrame = None  # long DataFrame
    offline: pd.DataFrame = None  # long DataFrame
    plate_mode: str = "unknown"  # 'microfluidic' | 'batch' | 'unknown'
    reservoir_rows: frozenset = field(default_factory=frozenset)  # e.g. {'A','B'}
    calibrated_data: dict = field(default_factory=dict)  # sheet name -> long DataFrame (Well,Time_h,Metric,Value)

    def treatment_for_well(self, well: str) -> str:
        if self.layout is None or well not in self.layout.index:
            return well
        treatment = self.layout.loc[well, "treatment"]
        return treatment if treatment else well

    def well_label(self, well: str) -> str:
        """Display label per convention: 'Condition (A01)'."""
        treatment = self.treatment_for_well(well)
        return f"{treatment} ({well})" if treatment != well else well

    def is_reservoir_well(self, well: str) -> bool:
        return bool(well) and well[0] in self.reservoir_rows

    def reservoir_partners(self, well: str) -> list[str]:
        """For a microfluidic cultivation well, return its feed reservoir wells
        (same column, rows A/B), e.g. 'C03' -> ['A03', 'B03']."""
        if self.plate_mode != "microfluidic" or self.is_reservoir_well(well):
            return []
        col = well[1:]
        return [f"{row}{col}" for row in sorted(self.reservoir_rows) if f"{row}{col}" in self.layout.index]

    def grouping_key(self, well: str) -> str:
        """Replicate-grouping key: for microfluidic cultivation wells this
        includes the well's own treatment plus its reservoir wells' treatments,
        so replicates are only combined when the well AND both its reservoirs
        share the same condition. Batch mode / reservoir wells: own treatment only.
        Returned as a single string (not a tuple) so pandas groupby stays fast.
        """
        key = [self.treatment_for_well(well)]
        key.extend(self.treatment_for_well(p) for p in self.reservoir_partners(well))
        return "\x1f".join(key)

    def legend_label(self, well: str, fields: tuple = ("cultivation",)) -> str:
        """Build a legend label from the requested components.

        fields may contain 'cultivation', 'reservoir_a', 'reservoir_b'. The
        well ID is intentionally not an option here: when aggregating
        replicates it would put each well in its own legend group (since
        aggregation groups by this text), silently defeating the mean/std
        combination.
        """
        parts = []
        if "cultivation" in fields:
            parts.append(self.treatment_for_well(well))
        partners = {p[0]: p for p in self.reservoir_partners(well)}
        if "reservoir_a" in fields and "A" in partners:
            parts.append(f"A:{self.treatment_for_well(partners['A'])}")
        if "reservoir_b" in fields and "B" in partners:
            parts.append(f"B:{self.treatment_for_well(partners['B'])}")
        return " | ".join(parts) if parts else well

    def condition_label(self, well: str) -> str:
        """Full descriptive condition label (cultivation + both reservoirs when
        applicable), used to enumerate/filter the exact set of distinct
        treatments - unlike legend_label this is not user-configurable, so two
        wells only share a label when they are true replicates."""
        return self.legend_label(well, ("cultivation", "reservoir_a", "reservoir_b"))

    def channel_options(self) -> list[tuple[int, str]]:
        """List of (channel_number, display_name) sorted by channel number."""
        return [
            (num, f"{info.name} (Channel {num})")
            for num, info in sorted(self.channels.items())
        ]


def _read_rows(ws) -> list[tuple]:
    return list(ws.iter_rows(values_only=True))


def parse_metadata(wb) -> tuple[dict, dict[int, ChannelInfo]]:
    ws = wb["MetaData"]
    metadata: dict = {}
    channels: dict[int, ChannelInfo] = {}
    channel_pattern = re.compile(r"^Channel (\d+) (Name|Gain|Calibration)$")
    for row in _read_rows(ws):
        if not row or row[0] is None:
            continue
        key, value = row[0], row[1] if len(row) > 1 else None
        match = channel_pattern.match(str(key))
        if match:
            num = int(match.group(1))
            field_name = match.group(2).lower()
            info = channels.setdefault(num, ChannelInfo(number=num, name=f"Channel {num}"))
            setattr(info, field_name, value)
        else:
            metadata[str(key)] = value
    return metadata, channels


def parse_layout(wb) -> pd.DataFrame:
    ws = wb["LayoutData"]
    rows = _read_rows(ws)
    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    records = []
    for row in rows[1:]:
        row_dict = dict(zip(header, row))
        well = row_dict.get("Well")
        if not well or not WELL_RE.match(str(well)):
            continue
        records.append(
            {
                "Well": well,
                "start_volume": row_dict.get("Start Volume"),
                "max_volume": row_dict.get("Max Volume"),
                "description": row_dict.get("Description"),
                "treatment": _clean_text(row_dict.get("Description")) or well,
            }
        )
    df = pd.DataFrame.from_records(records).set_index("Well")
    return df


def parse_process_data(wb) -> pd.DataFrame:
    ws = wb["ProcessData"]
    rows = _read_rows(ws)
    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    data = [row for row in rows[1:] if row and row[0] is not None]
    df = pd.DataFrame(data, columns=header)
    rename = {}
    for col in df.columns:
        if _norm_time_col(col):
            rename[col] = "Time_h"
    df = df.rename(columns=rename)
    for col in df.columns:
        if col != "Cycle":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _parse_wide_well_sheet(ws, default_metric: str) -> pd.DataFrame:
    """Parse a Channel/Volumes-style sheet into long format.

    Columns are 'Cycle', a time column, then either bare well ids or
    '<Metric>_<Well>' columns. Rows above the first row with a numeric
    Cycle value are treated as auxiliary header/metadata rows and skipped.
    """
    rows = _read_rows(ws)
    header = rows[0]
    col_specs: list[tuple[int, str, str]] = []  # (col_index, metric, well)
    for idx, name in enumerate(header):
        if idx == 0 or name is None:
            continue
        if _norm_time_col(name):
            continue
        name = str(name)
        match = METRIC_WELL_RE.match(name)
        if match:
            metric, well = match.group(1), match.group(2)
        elif WELL_RE.match(name):
            metric, well = default_metric, name
        else:
            continue
        col_specs.append((idx, metric, well))

    time_idx = 1
    records = []
    for row in rows[1:]:
        cycle = row[0]
        if cycle is None or not isinstance(cycle, (int, float)):
            continue
        time_h = row[time_idx]
        for col_idx, metric, well in col_specs:
            value = row[col_idx] if col_idx < len(row) else None
            if value is None:
                continue
            records.append(
                {
                    "Cycle": cycle,
                    "Time_h": time_h,
                    "Well": well,
                    "Metric": metric,
                    "Value": value,
                }
            )
    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
        df = df.dropna(subset=["Value"])
    return df


def parse_offline_data(wb) -> pd.DataFrame:
    """Each non-'Well' column (e.g. 'Backscatter_start', 'OD_end') is its own
    independent variable - the '_start'/'_end' suffix is just part of the
    variable name, not a separate dimension to split on."""
    if "OfflineData" not in wb.sheetnames:
        return pd.DataFrame()
    ws = wb["OfflineData"]
    rows = _read_rows(ws)
    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    records = []
    for row in rows[1:]:
        row_dict = dict(zip(header, row))
        well = row_dict.get("Well")
        if not well or not WELL_RE.match(str(well)):
            continue
        for col_name, value in row_dict.items():
            if col_name == "Well" or value is None:
                continue
            records.append(
                {
                    "Well": well,
                    "Metric": col_name,
                    "Value": pd.to_numeric(value, errors="coerce"),
                }
            )
    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df = df.dropna(subset=["Value"])
    return df


KNOWN_SHEET_NAMES = {"MetaData", "LayoutData", "ProcessData", "Volumes", "OfflineData"}


def parse_calibrated_sheet(ws) -> pd.DataFrame:
    """Parse a derived signal sheet written back by the app (e.g. a
    calibrated biomass curve): header 'Time_h' + one column per well."""
    rows = _read_rows(ws)
    if not rows:
        return pd.DataFrame(columns=["Well", "Time_h", "Value"])
    header = rows[0]
    wells = [str(c) for c in header[1:] if c is not None]
    records = []
    for row in rows[1:]:
        time_h = row[0] if row else None
        if time_h is None:
            continue
        for idx, well in enumerate(wells, start=1):
            if idx >= len(row) or row[idx] is None:
                continue
            records.append({"Well": well, "Time_h": time_h, "Value": row[idx]})
    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
        df = df.dropna(subset=["Value"])
    return df


def load_biolector_excel(path_or_buffer) -> BioLectorDataset:
    wb = openpyxl.load_workbook(path_or_buffer, data_only=True, read_only=True)

    metadata, channels = parse_metadata(wb)
    layout = parse_layout(wb)
    process_data = parse_process_data(wb)
    offline = parse_offline_data(wb)

    channel_data: dict[int, pd.DataFrame] = {}
    for sheet_name in wb.sheetnames:
        match = CHANNEL_SHEET_RE.match(sheet_name)
        if not match:
            continue
        num = int(match.group(1))
        info = channels.get(num)
        default_metric = info.name if info else sheet_name
        channel_data[num] = _parse_wide_well_sheet(wb[sheet_name], default_metric)
        if num not in channels:
            channels[num] = ChannelInfo(number=num, name=sheet_name)

    volumes = pd.DataFrame()
    if "Volumes" in wb.sheetnames:
        volumes = _parse_wide_well_sheet(wb["Volumes"], default_metric="Volume")

    calibrated_data: dict[str, pd.DataFrame] = {}
    for sheet_name in wb.sheetnames:
        if sheet_name in KNOWN_SHEET_NAMES or CHANNEL_SHEET_RE.match(sheet_name):
            continue
        ws = wb[sheet_name]
        first_row = next(iter(ws.iter_rows(min_row=1, max_row=1, values_only=True)), None)
        if not first_row or not _norm_time_col(first_row[0]):
            continue
        df = parse_calibrated_sheet(ws)
        if df.empty:
            continue
        df["Metric"] = sheet_name
        calibrated_data[sheet_name] = df

    wb.close()

    plate_mode, reservoir_rows = detect_plate_mode(metadata.get("MTP Type"))

    return BioLectorDataset(
        metadata=metadata,
        channels=channels,
        layout=layout,
        process_data=process_data,
        channel_data=channel_data,
        volumes=volumes,
        offline=offline,
        plate_mode=plate_mode,
        reservoir_rows=reservoir_rows,
        calibrated_data=calibrated_data,
    )
