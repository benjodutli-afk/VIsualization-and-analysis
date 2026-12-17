"""Writes calculated results back into the original BioLector export file.

Uses a normal (non read-only, non data_only) openpyxl load so existing
formulas/formatting on untouched sheets are preserved - only the sheets we
explicitly touch are replaced/updated.
"""

from __future__ import annotations

import openpyxl
import pandas as pd

MAX_SHEET_NAME_LEN = 31  # Excel's hard limit


def safe_sheet_name(name: str) -> str:
    cleaned = "".join(c for c in name if c not in r'[]:*?/\\')
    return cleaned[:MAX_SHEET_NAME_LEN]


def save_calibrated_channel(
    path: str, sheet_name: str, curves_df: pd.DataFrame, value_col: str = "CalibratedValue"
) -> None:
    """Write a new sheet (replacing it if it already exists) with columns
    Time_h, <well1>, <well2>, ... holding the `value_col` signal."""
    sheet_name = safe_sheet_name(sheet_name)
    pivot = curves_df.pivot(index="Time_h", columns="Well", values=value_col)
    pivot = pivot.reindex(columns=sorted(pivot.columns))

    wb = openpyxl.load_workbook(path)
    if sheet_name in wb.sheetnames:
        del wb[sheet_name]
    ws = wb.create_sheet(sheet_name)
    ws.append(["Time_h"] + list(pivot.columns))
    for time_h, row in pivot.iterrows():
        ws.append([time_h] + [None if pd.isna(v) else float(v) for v in row])
    wb.save(path)


def save_offline_columns(path: str, sheet_name: str, new_columns: dict[str, dict[str, float]]) -> None:
    """Add or update columns in `sheet_name` (one row per well, matched by the
    existing 'Well' column), creating new header columns as needed."""
    wb = openpyxl.load_workbook(path)
    if sheet_name not in wb.sheetnames:
        raise ValueError(f"Sheet '{sheet_name}' not found in {path}")
    ws = wb[sheet_name]

    header = [cell.value for cell in ws[1]]
    if "Well" not in header:
        raise ValueError(f"Sheet '{sheet_name}' has no 'Well' column")
    well_col_idx = header.index("Well") + 1

    well_to_row = {}
    for r in range(2, ws.max_row + 1):
        well = ws.cell(row=r, column=well_col_idx).value
        if well:
            well_to_row[well] = r

    for col_name, values in new_columns.items():
        if col_name in header:
            col_idx = header.index(col_name) + 1
        else:
            col_idx = len(header) + 1
            ws.cell(row=1, column=col_idx, value=col_name)
            header.append(col_name)
        for well, value in values.items():
            row = well_to_row.get(well)
            if row is None:
                continue
            ws.cell(row=row, column=col_idx).value = None if pd.isna(value) else float(value)

    wb.save(path)
