"""Desktop (PySide6) UI for exploring and comparing BioLector XT export files.

Run with:
    python -m biolector_tool.app
"""

from __future__ import annotations

import os

# Force matplotlib's Qt backend to use PySide6 (avoids a DLL clash on Windows
# when both PySide6 and PyQt6 are installed and matplotlib picks the wrong one).
os.environ.setdefault("QT_API", "pyside6")

import numpy as np
import pandas as pd

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.widgets import SpanSelector

from biolector_tool import growth, otr, stats, writer
from biolector_tool.manager import DatasetManager
from biolector_tool.processing import with_treatment
from biolector_tool.plotting import (
    LEGEND_FIELD_OPTIONS,
    available_channel_names,
    available_conditions,
    available_metrics,
    draw_growth_preview,
    draw_offline_bars,
    draw_offline_scatter,
    draw_our_preview,
    draw_process,
    draw_stats_plot,
    draw_timeseries,
    resolve_channel_dataframe,
)


def make_combo_searchable(combo: QComboBox) -> None:
    """Make a combo box type-to-search (case-insensitive, matches anywhere)."""
    if combo.property("searchable"):
        return
    combo.setProperty("searchable", True)
    combo.setEditable(True)
    combo.setInsertPolicy(QComboBox.NoInsert)
    completer = QCompleter(combo.model(), combo)
    completer.setCaseSensitivity(Qt.CaseInsensitive)
    completer.setFilterMode(Qt.MatchContains)
    completer.setCompletionMode(QCompleter.PopupCompletion)
    combo.setCompleter(completer)

    def restore_text() -> None:
        # Typed text that is not an item reverts to the current selection.
        if combo.findText(combo.currentText(), Qt.MatchExactly) < 0 and combo.currentIndex() >= 0:
            combo.setCurrentIndex(combo.currentIndex())
            combo.lineEdit().setText(combo.itemText(combo.currentIndex()))

    combo.lineEdit().editingFinished.connect(restore_text)
    combo.lineEdit().setPlaceholderText("Type to search...")


def filter_list_items(widget: QListWidget, text: str) -> None:
    needle = text.strip().lower()
    for i in range(widget.count()):
        item = widget.item(i)
        item.setHidden(bool(needle) and needle not in item.text().lower())


def _set_combo_items(combo: QComboBox, items: list[str]) -> None:
    make_combo_searchable(combo)
    current = combo.currentText()
    combo.blockSignals(True)
    combo.clear()
    combo.addItems(items)
    if current in items:
        combo.setCurrentText(current)
    elif items:
        combo.setCurrentIndex(0)
    combo.blockSignals(False)


def _fill_table(table: QTableWidget, headers: list[str], rows: list[list[object]]) -> None:
    table.clear()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            table.setItem(r, c, QTableWidgetItem("" if value is None else str(value)))
    table.resizeColumnsToContents()


class ConditionListWidget(QListWidget):
    """Checkable list of condition/treatment names, used as a shared filter."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.itemChanged.connect(lambda _: self.changed.emit())

    def set_items(self, items: list[str]) -> None:
        previously_checked = {
            self.item(i).text() for i in range(self.count()) if self.item(i).checkState() == Qt.Checked
        }
        if not {self.item(i).text() for i in range(self.count())} & set(items):
            previously_checked = set()  # entirely new list (e.g. another experiment): start with all checked
        self.blockSignals(True)
        self.clear()
        for name in items:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            checked = name in previously_checked or not previously_checked
            item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            self.addItem(item)
        self.blockSignals(False)

    def selected(self) -> set:
        return {self.item(i).text() for i in range(self.count()) if self.item(i).checkState() == Qt.Checked}

    # Select/clear only touch items visible under the current search filter.
    def select_all(self) -> None:
        self.blockSignals(True)
        for i in range(self.count()):
            if not self.item(i).isHidden():
                self.item(i).setCheckState(Qt.Checked)
        self.blockSignals(False)
        self.changed.emit()

    def clear_all(self) -> None:
        self.blockSignals(True)
        for i in range(self.count()):
            if not self.item(i).isHidden():
                self.item(i).setCheckState(Qt.Unchecked)
        self.blockSignals(False)
        self.changed.emit()


def _with_select_clear(widget: QListWidget) -> QWidget:
    """Wrap a checkable list widget with a search box and 'Select all' / 'Clear all' buttons."""
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    search = QLineEdit()
    search.setPlaceholderText("Search...")
    search.setClearButtonEnabled(True)
    search.textChanged.connect(lambda text: filter_list_items(widget, text))
    layout.addWidget(search)
    buttons = QHBoxLayout()
    select_all_btn = QPushButton("Select all")
    select_all_btn.clicked.connect(widget.select_all)
    clear_all_btn = QPushButton("Clear all")
    clear_all_btn.clicked.connect(widget.clear_all)
    buttons.addWidget(select_all_btn)
    buttons.addWidget(clear_all_btn)
    layout.addLayout(buttons)
    layout.addWidget(widget)
    return container


class LegendFieldsWidget(QListWidget):
    """Checkable list controlling which components appear in plot legends
    (cultivation condition, reservoir A/B condition for microfluidic plates).
    Only 'cultivation' is checked by default."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setMaximumHeight(110)
        for key, label in LEGEND_FIELD_OPTIONS:
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, key)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if key == "cultivation" else Qt.Unchecked)
            self.addItem(item)
        self.itemChanged.connect(lambda _: self.changed.emit())

    def selected(self) -> tuple:
        keys = [
            self.item(i).data(Qt.UserRole)
            for i in range(self.count())
            if self.item(i).checkState() == Qt.Checked
        ]
        return tuple(keys) or ("cultivation",)


class PlotCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.figure = Figure(figsize=(7, 5))
        self.canvas = FigureCanvasQTAgg(self.figure)
        toolbar = NavigationToolbar2QT(self.canvas, self)
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("Default plot title")
        self.title_edit.setClearButtonEnabled(True)
        self.title_edit.textChanged.connect(self._apply_title)
        self._title_axes = None
        self._default_title = ""
        self._uses_suptitle = False
        title_row = QHBoxLayout()
        title_row.addWidget(QLabel("Plot title"))
        title_row.addWidget(self.title_edit)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(toolbar)
        layout.addLayout(title_row)
        layout.addWidget(self.canvas)

    def _apply_title(self) -> None:
        if self._title_axes is not None and self._title_axes in self.figure.axes:
            title = self.title_edit.text().strip() or self._default_title
            if self._uses_suptitle:
                self.figure.suptitle(title)
            else:
                self._title_axes.set_title(title)
        self.canvas.draw_idle()

    def redraw(self) -> None:
        axes = self.figure.axes
        if not axes:
            self._title_axes = None
        elif self._title_axes is not axes[0]:
            self._title_axes = axes[0]
            self._uses_suptitle = bool(self.figure.get_suptitle())
            self._default_title = self.figure.get_suptitle() if self._uses_suptitle else axes[0].get_title()
        self._apply_title()


class LazyRefreshTab(QWidget):
    """Base for tabs whose refresh()/plot() re-groups and redraws data.

    Recomputing and redrawing on every experiment-list change is wasted work
    for tabs that aren't currently visible (Qt hides inactive QTabWidget
    pages), so we defer their refresh until the tab is actually shown. This
    avoids replotting every tab on each checkbox click, which is what made
    the UI feel sluggish with several experiments loaded.
    """

    def __init__(self):
        super().__init__()
        self._dirty = True

    def _on_experiments_changed(self) -> None:
        self._dirty = True
        if self.isVisible():
            self.refresh()
            self._dirty = False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._dirty:
            self.refresh()
            self._dirty = False

    def refresh(self) -> None:
        raise NotImplementedError


class ExperimentsPanel(QWidget):
    """Sidebar: load/remove Excel files, tick which ones are active in plots."""

    changed = Signal()

    def __init__(self, manager: DatasetManager):
        super().__init__()
        self.manager = manager
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_widget.itemChanged.connect(lambda _: self.changed.emit())

        add_btn = QPushButton("Add Excel file(s)...")
        add_btn.clicked.connect(self.add_files)
        remove_btn = QPushButton("Remove selected")
        remove_btn.clicked.connect(self.remove_selected)
        select_all_btn = QPushButton("Select all")
        select_all_btn.clicked.connect(self.select_all)
        clear_all_btn = QPushButton("Clear all")
        clear_all_btn.clicked.connect(self.clear_all)

        toggle_row = QHBoxLayout()
        toggle_row.addWidget(select_all_btn)
        toggle_row.addWidget(clear_all_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Loaded experiments"))
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Search experiments...")
        self.search_box.setClearButtonEnabled(True)
        self.search_box.textChanged.connect(lambda text: filter_list_items(self.list_widget, text))
        layout.addWidget(self.search_box)
        layout.addWidget(self.list_widget)
        layout.addLayout(toggle_row)
        layout.addWidget(add_btn)
        layout.addWidget(remove_btn)

    def add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Open BioLector export(s)", "", "Excel Files (*.xlsx)")
        if not paths:
            return
        for path in paths:
            try:
                label = self.manager.add(path)
            except Exception as exc:  # noqa: BLE001 - surface any load error to the user
                QMessageBox.warning(self, "Failed to load file", f"{path}\n\n{exc}")
                continue
            item = QListWidgetItem(label)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.list_widget.addItem(item)
        self.changed.emit()

    def remove_selected(self) -> None:
        for item in self.list_widget.selectedItems():
            self.manager.remove(item.text())
            self.list_widget.takeItem(self.list_widget.row(item))
        self.changed.emit()

    def select_all(self) -> None:
        self.list_widget.blockSignals(True)
        for i in range(self.list_widget.count()):
            if not self.list_widget.item(i).isHidden():
                self.list_widget.item(i).setCheckState(Qt.Checked)
        self.list_widget.blockSignals(False)
        self.changed.emit()

    def clear_all(self) -> None:
        self.list_widget.blockSignals(True)
        for i in range(self.list_widget.count()):
            if not self.list_widget.item(i).isHidden():
                self.list_widget.item(i).setCheckState(Qt.Unchecked)
        self.list_widget.blockSignals(False)
        self.changed.emit()

    def checked_experiments(self) -> list[tuple[str, object]]:
        result = []
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item.checkState() == Qt.Checked:
                dataset = self.manager.get(item.text())
                if dataset is not None:
                    result.append((item.text(), dataset))
        return result

    def reload_experiment(self, label: str) -> str | None:
        """Re-read an experiment's Excel file from disk (e.g. after writing
        calculated results into it) while preserving its list position/checked
        state. Returns the (possibly renamed) new label, or None on failure."""
        exp = self.manager.experiments.get(label)
        if exp is None:
            return None
        path = exp.path
        item = next((self.list_widget.item(i) for i in range(self.list_widget.count())
                     if self.list_widget.item(i).text() == label), None)
        checked = item.checkState() if item else Qt.Checked
        self.manager.remove(label)
        try:
            new_label = self.manager.add(path)
        except Exception:
            if item:
                self.list_widget.takeItem(self.list_widget.row(item))
            self.changed.emit()
            raise
        if item:
            item.setText(new_label)
            item.setCheckState(checked)
        self.changed.emit()
        return new_label


class ChannelsTab(LazyRefreshTab):
    def __init__(self, panel: ExperimentsPanel):
        super().__init__()
        self.panel = panel
        self.experiments: list[tuple[str, object]] = []

        self.channel_combo = QComboBox()
        self.channel_combo.currentTextChanged.connect(self._update_metrics)
        self.metric_combo = QComboBox()
        self.metric_combo.currentTextChanged.connect(self.plot)
        self.aggregate_cb = QCheckBox("Combine replicates (mean ± std)")
        self.aggregate_cb.setChecked(True)
        self.aggregate_cb.toggled.connect(self.plot)
        self.legend_fields = LegendFieldsWidget()
        self.legend_fields.changed.connect(self.plot)
        self.conditions_list = ConditionListWidget()
        self.conditions_list.changed.connect(self.plot)
        self.canvas = PlotCanvas()

        controls = QVBoxLayout()
        controls.addWidget(QLabel("Channel"))
        controls.addWidget(self.channel_combo)
        controls.addWidget(QLabel("Metric"))
        controls.addWidget(self.metric_combo)
        controls.addWidget(self.aggregate_cb)
        controls.addWidget(QLabel("Show in legend"))
        controls.addWidget(self.legend_fields)
        controls.addWidget(QLabel("Conditions"))
        controls.addWidget(_with_select_clear(self.conditions_list))
        controls_widget = QWidget()
        controls_widget.setLayout(controls)

        splitter = QSplitter()
        splitter.addWidget(controls_widget)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

        panel.changed.connect(self._on_experiments_changed)

    def refresh(self) -> None:
        self.experiments = self.panel.checked_experiments()
        _set_combo_items(self.channel_combo, available_channel_names(self.experiments))
        self._update_metrics()

    def _update_metrics(self) -> None:
        channel_name = self.channel_combo.currentText()
        _set_combo_items(
            self.metric_combo, available_metrics(self.experiments, "channel_data", channel_name)
        )
        self.conditions_list.set_items(available_conditions(self.experiments))
        self.plot()

    def plot(self) -> None:
        channel_name = self.channel_combo.currentText()
        metric = self.metric_combo.currentText()
        if not self.experiments or not channel_name or not metric:
            self.canvas.figure.clf()
            self.canvas.redraw()
            return
        draw_timeseries(
            self.canvas.figure,
            self.experiments,
            metric,
            channel_name=channel_name,
            df_attr="channel_data",
            conditions=self.conditions_list.selected(),
            aggregate=self.aggregate_cb.isChecked(),
            legend_fields=self.legend_fields.selected(),
        )
        self.canvas.redraw()


class VolumesTab(LazyRefreshTab):
    def __init__(self, panel: ExperimentsPanel):
        super().__init__()
        self.panel = panel
        self.experiments: list[tuple[str, object]] = []

        self.metric_combo = QComboBox()
        self.metric_combo.currentTextChanged.connect(self.plot)
        self.aggregate_cb = QCheckBox("Combine replicates (mean ± std)")
        self.aggregate_cb.setChecked(True)
        self.aggregate_cb.toggled.connect(self.plot)
        self.legend_fields = LegendFieldsWidget()
        self.legend_fields.changed.connect(self.plot)
        self.conditions_list = ConditionListWidget()
        self.conditions_list.changed.connect(self.plot)
        self.canvas = PlotCanvas()

        controls = QVBoxLayout()
        controls.addWidget(QLabel("Metric"))
        controls.addWidget(self.metric_combo)
        controls.addWidget(self.aggregate_cb)
        controls.addWidget(QLabel("Show in legend"))
        controls.addWidget(self.legend_fields)
        controls.addWidget(QLabel("Conditions"))
        controls.addWidget(_with_select_clear(self.conditions_list))
        controls_widget = QWidget()
        controls_widget.setLayout(controls)

        splitter = QSplitter()
        splitter.addWidget(controls_widget)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

        panel.changed.connect(self._on_experiments_changed)

    def refresh(self) -> None:
        self.experiments = self.panel.checked_experiments()
        _set_combo_items(self.metric_combo, available_metrics(self.experiments, "volumes"))
        self.conditions_list.set_items(available_conditions(self.experiments))
        self.plot()

    def plot(self) -> None:
        metric = self.metric_combo.currentText()
        if not self.experiments or not metric:
            self.canvas.figure.clf()
            self.canvas.redraw()
            return
        draw_timeseries(
            self.canvas.figure,
            self.experiments,
            metric,
            df_attr="volumes",
            conditions=self.conditions_list.selected(),
            aggregate=self.aggregate_cb.isChecked(),
            legend_fields=self.legend_fields.selected(),
        )
        self.canvas.redraw()


class OfflineTab(LazyRefreshTab):
    def __init__(self, panel: ExperimentsPanel):
        super().__init__()
        self.panel = panel
        self.experiments: list[tuple[str, object]] = []
        # Created first: some widgets below trigger plot() via signals fired
        # while setting their initial value, which needs self.canvas to exist.
        self.canvas = PlotCanvas()

        self.bar_mode_rb = QRadioButton("Compare variables per condition")
        self.bar_mode_rb.setChecked(True)
        self.scatter_mode_rb = QRadioButton("Scatter (variable vs variable)")
        self.bar_mode_rb.toggled.connect(self._on_mode_changed)

        # Bar mode: pick one or more independent offline variables.
        self.metrics_list = ConditionListWidget()
        self.metrics_list.changed.connect(self.plot)

        self.style_combo = QComboBox()
        self.style_combo.addItems(["Dot plot", "Bar plot", "Violin plot"])
        self.style_combo.currentTextChanged.connect(self.plot)

        self.yaxis_auto_cb = QCheckBox("Auto-scale Y axis")
        self.yaxis_auto_cb.setChecked(True)
        self.yaxis_auto_cb.toggled.connect(self._on_yaxis_auto_toggled)
        self.yaxis_min_spin = QDoubleSpinBox()
        self.yaxis_max_spin = QDoubleSpinBox()
        for spin in (self.yaxis_min_spin, self.yaxis_max_spin):
            spin.setRange(-1e9, 1e9)
            spin.setDecimals(3)
            spin.valueChanged.connect(self.plot)
        self.yaxis_max_spin.blockSignals(True)
        self.yaxis_max_spin.setValue(1.0)
        self.yaxis_max_spin.blockSignals(False)
        yaxis_row = QHBoxLayout()
        yaxis_row.addWidget(QLabel("min"))
        yaxis_row.addWidget(self.yaxis_min_spin)
        yaxis_row.addWidget(QLabel("max"))
        yaxis_row.addWidget(self.yaxis_max_spin)
        self.yaxis_min_spin.setEnabled(False)
        self.yaxis_max_spin.setEnabled(False)

        # Scatter mode: pick exactly one variable per axis.
        self.x_combo = QComboBox()
        self.x_combo.currentTextChanged.connect(self.plot)
        self.y_combo = QComboBox()
        self.y_combo.currentTextChanged.connect(self.plot)
        scatter_widget = QWidget()
        scatter_layout = QVBoxLayout(scatter_widget)
        scatter_layout.setContentsMargins(0, 0, 0, 0)
        scatter_layout.addWidget(QLabel("X variable"))
        scatter_layout.addWidget(self.x_combo)
        scatter_layout.addWidget(QLabel("Y variable"))
        scatter_layout.addWidget(self.y_combo)

        self.metric_stack = QStackedWidget()
        self.metric_stack.addWidget(_with_select_clear(self.metrics_list))
        self.metric_stack.addWidget(scatter_widget)

        self.aggregate_cb = QCheckBox("Combine replicates (mean ± std)")
        self.aggregate_cb.setChecked(True)
        self.aggregate_cb.toggled.connect(self.plot)
        self.legend_fields = LegendFieldsWidget()
        self.legend_fields.changed.connect(self.plot)
        self.conditions_list = ConditionListWidget()
        self.conditions_list.changed.connect(self.plot)

        controls = QVBoxLayout()
        controls.addWidget(self.bar_mode_rb)
        controls.addWidget(self.scatter_mode_rb)
        controls.addWidget(QLabel("Variable(s)"))
        controls.addWidget(self.metric_stack)
        controls.addWidget(QLabel("Plot style"))
        controls.addWidget(self.style_combo)
        controls.addWidget(self.aggregate_cb)
        controls.addWidget(self.yaxis_auto_cb)
        controls.addLayout(yaxis_row)
        controls.addWidget(QLabel("Show in legend"))
        controls.addWidget(self.legend_fields)
        controls.addWidget(QLabel("Conditions"))
        controls.addWidget(_with_select_clear(self.conditions_list))
        controls_widget = QWidget()
        controls_widget.setLayout(controls)

        splitter = QSplitter()
        splitter.addWidget(controls_widget)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

        panel.changed.connect(self._on_experiments_changed)

    def _on_mode_changed(self) -> None:
        self.metric_stack.setCurrentIndex(0 if self.bar_mode_rb.isChecked() else 1)
        self.plot()

    def _on_yaxis_auto_toggled(self) -> None:
        enabled = not self.yaxis_auto_cb.isChecked()
        self.yaxis_min_spin.setEnabled(enabled)
        self.yaxis_max_spin.setEnabled(enabled)
        self.plot()

    def refresh(self) -> None:
        self.experiments = self.panel.checked_experiments()
        metrics = available_metrics(self.experiments, "offline")
        self.metrics_list.set_items(metrics)
        _set_combo_items(self.x_combo, metrics)
        _set_combo_items(self.y_combo, metrics)
        self.conditions_list.set_items(available_conditions(self.experiments))
        self.plot()

    def plot(self) -> None:
        if not self.experiments:
            self.canvas.figure.clf()
            self.canvas.redraw()
            return
        if self.bar_mode_rb.isChecked():
            metrics = sorted(self.metrics_list.selected())
            if not metrics:
                self.canvas.figure.clf()
                self.canvas.redraw()
                return
            style = {"Dot plot": "dot", "Bar plot": "bar", "Violin plot": "violin"}[self.style_combo.currentText()]
            draw_offline_bars(
                self.canvas.figure,
                self.experiments,
                metrics,
                conditions=self.conditions_list.selected(),
                aggregate=self.aggregate_cb.isChecked(),
                legend_fields=self.legend_fields.selected(),
                ylim=None if self.yaxis_auto_cb.isChecked() else (self.yaxis_min_spin.value(), self.yaxis_max_spin.value()),
                style=style,
            )
        else:
            metric_x, metric_y = self.x_combo.currentText(), self.y_combo.currentText()
            if not metric_x or not metric_y:
                self.canvas.figure.clf()
                self.canvas.redraw()
                return
            draw_offline_scatter(
                self.canvas.figure,
                self.experiments,
                metric_x,
                metric_y,
                conditions=self.conditions_list.selected(),
                aggregate=self.aggregate_cb.isChecked(),
                legend_fields=self.legend_fields.selected(),
            )
        self.canvas.redraw()


class ProcessTab(LazyRefreshTab):
    def __init__(self, panel: ExperimentsPanel):
        super().__init__()
        self.panel = panel
        self.experiments: list[tuple[str, object]] = []

        self.params_list = ConditionListWidget()
        self.params_list.changed.connect(self.plot)
        self.canvas = PlotCanvas()

        controls = QVBoxLayout()
        controls.addWidget(QLabel("Parameters"))
        controls.addWidget(_with_select_clear(self.params_list))
        controls_widget = QWidget()
        controls_widget.setLayout(controls)

        splitter = QSplitter()
        splitter.addWidget(controls_widget)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

        panel.changed.connect(self._on_experiments_changed)

    def refresh(self) -> None:
        self.experiments = self.panel.checked_experiments()
        params: set[str] = set()
        for _, ds in self.experiments:
            if ds.process_data is not None and not ds.process_data.empty:
                params.update(c for c in ds.process_data.columns if c not in ("Cycle", "Time_h"))
        self.params_list.set_items(sorted(params))
        self.plot()

    def plot(self) -> None:
        selected = [p for p in self.params_list.selected()]
        selected.sort()
        if not self.experiments or not selected:
            self.canvas.figure.clf()
            self.canvas.redraw()
            return
        draw_process(self.canvas.figure, self.experiments, selected)
        self.canvas.redraw()


CALIBRATION_LABELS = {
    "Two-point (offline OD)": growth.CALIBRATION_TWO_POINT,
    "Offset subtraction": growth.CALIBRATION_OFFSET,
}


class SaveNamesDialog(QDialog):
    """Lets the user pick the sheet/column names used when writing growth-rate
    results into the Excel file, pre-filled with sensible defaults."""

    def __init__(self, parent, defaults: dict[str, str], show_sheet_name: bool):
        super().__init__(parent)
        self.setWindowTitle("Name the variables to save")
        self.sheet_name_edit = QLineEdit(defaults["sheet_name"])
        self.mu_col_edit = QLineEdit(defaults["mu_col"])
        self.doubling_col_edit = QLineEdit(defaults["doubling_col"])
        self.r2_col_edit = QLineEdit(defaults["r2_col"])

        form = QFormLayout()
        if show_sheet_name:
            form.addRow("Calibrated signal sheet name", self.sheet_name_edit)
        form.addRow("Growth rate column name", self.mu_col_edit)
        form.addRow("Doubling time column name", self.doubling_col_edit)
        form.addRow("R\u00b2 column name", self.r2_col_edit)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def names(self, defaults: dict[str, str]) -> dict[str, str]:
        return {
            "sheet_name": self.sheet_name_edit.text().strip() or defaults["sheet_name"],
            "mu_col": self.mu_col_edit.text().strip() or defaults["mu_col"],
            "doubling_col": self.doubling_col_edit.text().strip() or defaults["doubling_col"],
            "r2_col": self.r2_col_edit.text().strip() or defaults["r2_col"],
        }


class GrowthRateTab(LazyRefreshTab):
    """Computes the maximum specific growth rate (mu) from a biomass channel
    within a user-chosen exponential-phase time window, optionally correcting
    the uncalibrated signal's offset first. Operates on one experiment at a
    time (unlike the overlay tabs) since results can be written back into
    that experiment's Excel file."""

    def __init__(self, panel: ExperimentsPanel, manager: DatasetManager):
        super().__init__()
        self.panel = panel
        self.manager = manager
        self.dataset = None
        self.curves_df = None
        self.results_df = None
        self._span_selector = None
        # Created first: some widgets below trigger a (re)draw via signals
        # fired while setting their initial value, which needs these to exist.
        self.canvas = PlotCanvas()
        self.results_table = QTableWidget()

        self.experiment_combo = QComboBox()
        self.experiment_combo.currentTextChanged.connect(self._on_experiment_changed)
        self.channel_combo = QComboBox()
        self.channel_combo.currentTextChanged.connect(self._update_metrics)
        self.metric_combo = QComboBox()
        self.metric_combo.currentTextChanged.connect(self._recompute_and_draw)

        self.calibration_combo = QComboBox()
        self.calibration_combo.addItems(list(CALIBRATION_LABELS))
        self.calibration_combo.currentTextChanged.connect(self._on_calibration_changed)
        self.offline_start_combo = QComboBox()
        self.offline_start_combo.currentTextChanged.connect(self._recompute_and_draw)
        self.offline_end_combo = QComboBox()
        self.offline_end_combo.currentTextChanged.connect(self._recompute_and_draw)

        self.t1_spin = QDoubleSpinBox()
        self.t2_spin = QDoubleSpinBox()
        for spin in (self.t1_spin, self.t2_spin):
            spin.setRange(0.0, 10_000.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.5)
            spin.valueChanged.connect(self._recompute_and_draw)
        self.t2_spin.blockSignals(True)
        self.t2_spin.setValue(10.0)
        self.t2_spin.blockSignals(False)

        self.legend_fields = LegendFieldsWidget()
        self.legend_fields.changed.connect(self._recompute_and_draw)
        self.conditions_list = ConditionListWidget()
        self.conditions_list.changed.connect(self._recompute_and_draw)

        self.volume_correction_cb = QCheckBox("Correct for fed-batch dilution (\u03bc = d ln(X\u00b7V)/dt)")
        self.volume_correction_cb.toggled.connect(self._on_volume_correction_toggled)
        self.volume_metric_combo = QComboBox()
        self.volume_metric_combo.currentTextChanged.connect(self._recompute_and_draw)

        save_btn = QPushButton("Save to Excel...")
        save_btn.clicked.connect(self.save_to_excel)

        controls = QVBoxLayout()
        controls.addWidget(QLabel("Experiment"))
        controls.addWidget(self.experiment_combo)
        controls.addWidget(QLabel("Biomass channel"))
        controls.addWidget(self.channel_combo)
        controls.addWidget(QLabel("Metric"))
        controls.addWidget(self.metric_combo)
        controls.addWidget(QLabel("Calibration"))
        controls.addWidget(self.calibration_combo)
        controls.addWidget(QLabel("Offline OD at start"))
        controls.addWidget(self.offline_start_combo)
        controls.addWidget(QLabel("Offline OD at end"))
        controls.addWidget(self.offline_end_combo)
        window_row = QHBoxLayout()
        window_row.addWidget(QLabel("Window start [h]"))
        window_row.addWidget(self.t1_spin)
        window_row.addWidget(QLabel("end [h]"))
        window_row.addWidget(self.t2_spin)
        controls.addLayout(window_row)
        controls.addWidget(QLabel("(drag on the plot to set the window)"))
        controls.addWidget(self.volume_correction_cb)
        controls.addWidget(QLabel("Volume metric"))
        controls.addWidget(self.volume_metric_combo)
        controls.addWidget(QLabel("Show in legend"))
        controls.addWidget(self.legend_fields)
        controls.addWidget(QLabel("Conditions"))
        controls.addWidget(_with_select_clear(self.conditions_list))
        controls.addWidget(save_btn)
        controls_widget = QWidget()
        controls_widget.setLayout(controls)

        right = QVBoxLayout()
        right.addWidget(self.canvas, stretch=3)
        right.addWidget(QLabel("Growth rate by condition"))
        right.addWidget(self.results_table, stretch=1)
        right_widget = QWidget()
        right_widget.setLayout(right)

        splitter = QSplitter()
        splitter.addWidget(controls_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

        self._on_calibration_changed()
        panel.changed.connect(self._on_experiments_changed)

    def refresh(self) -> None:
        _set_combo_items(self.experiment_combo, self.manager.labels())
        self._on_experiment_changed()

    def _on_calibration_changed(self) -> None:
        is_two_point = CALIBRATION_LABELS[self.calibration_combo.currentText()] == growth.CALIBRATION_TWO_POINT
        self.offline_start_combo.setEnabled(is_two_point)
        self.offline_end_combo.setEnabled(is_two_point)
        self._recompute_and_draw()

    def _on_volume_correction_toggled(self) -> None:
        self.volume_metric_combo.setEnabled(self.volume_correction_cb.isChecked())
        self._recompute_and_draw()

    def _on_experiment_changed(self) -> None:
        label = self.experiment_combo.currentText()
        self.dataset = self.manager.get(label) if label else None
        experiments = [(label, self.dataset)] if self.dataset is not None else []
        _set_combo_items(self.channel_combo, available_channel_names(experiments))
        offline_metrics = available_metrics(experiments, "offline")
        _set_combo_items(self.offline_start_combo, offline_metrics)
        _set_combo_items(self.offline_end_combo, offline_metrics)
        volume_metrics = available_metrics(experiments, "volumes")
        _set_combo_items(self.volume_metric_combo, volume_metrics)
        if "TotalWellVolume" in volume_metrics:
            self.volume_metric_combo.setCurrentText("TotalWellVolume")
        # Fed-batch (microfluidic) plates have a changing culture volume by
        # design, so default the dilution correction on for them.
        self.volume_correction_cb.blockSignals(True)
        self.volume_correction_cb.setChecked(
            self.dataset is not None and self.dataset.plate_mode == "microfluidic" and bool(volume_metrics)
        )
        self.volume_correction_cb.blockSignals(False)
        self.volume_metric_combo.setEnabled(self.volume_correction_cb.isChecked())
        self._update_metrics()

    def _update_metrics(self) -> None:
        experiments = [(self.experiment_combo.currentText(), self.dataset)] if self.dataset is not None else []
        channel_name = self.channel_combo.currentText()
        _set_combo_items(self.metric_combo, available_metrics(experiments, "channel_data", channel_name))
        self.conditions_list.set_items(available_conditions(experiments))
        self._recompute_and_draw()

    def _recompute_and_draw(self) -> None:
        self.curves_df = None
        self.results_df = None
        if self.dataset is None:
            self.canvas.figure.clf()
            self.canvas.redraw()
            self.results_table.clear()
            self.results_table.setRowCount(0)
            self.results_table.setColumnCount(0)
            return

        channel_name = self.channel_combo.currentText()
        metric = self.metric_combo.currentText()
        df = resolve_channel_dataframe(self.dataset, channel_name)
        if df is None or df.empty or not metric:
            self.canvas.figure.clf()
            self.canvas.redraw()
            return
        subset = df[df["Metric"] == metric]

        calibration = CALIBRATION_LABELS[self.calibration_combo.currentText()]
        t1, t2 = self.t1_spin.value(), self.t2_spin.value()
        conditions = self.conditions_list.selected()
        wells = [w for w in sorted(subset["Well"].unique()) if self.dataset.condition_label(w) in conditions]
        use_volume_correction = self.volume_correction_cb.isChecked()
        volume_metric = self.volume_metric_combo.currentText() or None

        self.curves_df, self.results_df = growth.compute_growth_rates(
            subset,
            self.dataset.offline,
            t1,
            t2,
            calibration,
            offline_start_metric=self.offline_start_combo.currentText() or None,
            offline_end_metric=self.offline_end_combo.currentText() or None,
            wells=wells,
            volume_df=self.dataset.volumes if use_volume_correction else None,
            volume_metric=volume_metric if use_volume_correction else None,
        )

        draw_growth_preview(
            self.canvas.figure,
            self.curves_df,
            self.results_df,
            self.dataset,
            t1,
            t2,
            conditions=None,
            legend_fields=self.legend_fields.selected(),
            volume_corrected=use_volume_correction,
        )
        if self.canvas.figure.axes:
            self._attach_span_selector(self.canvas.figure.axes[0])
        self.canvas.redraw()
        self._update_results_table()

    def _attach_span_selector(self, ax) -> None:
        self._span_selector = SpanSelector(
            ax,
            self._on_span_selected,
            "horizontal",
            useblit=True,
            props=dict(alpha=0.2, facecolor="tab:blue"),
        )

    def _on_span_selected(self, xmin: float, xmax: float) -> None:
        if xmax - xmin < 1e-6:
            return
        self.t1_spin.blockSignals(True)
        self.t2_spin.blockSignals(True)
        self.t1_spin.setValue(round(xmin, 2))
        self.t2_spin.setValue(round(xmax, 2))
        self.t1_spin.blockSignals(False)
        self.t2_spin.blockSignals(False)
        self._recompute_and_draw()

    def _update_results_table(self) -> None:
        if self.results_df is None or self.results_df.empty:
            self.results_table.clear()
            self.results_table.setRowCount(0)
            self.results_table.setColumnCount(0)
            return
        agg = growth.aggregate_results_by_condition(self.results_df, self.dataset)
        rows = [
            [
                row["Legend"],
                int(row["N"]),
                round(row["Mu_mean"], 4),
                round(row["Mu_std"], 4),
                round(row["DoublingTime_h"], 2) if row["DoublingTime_h"] == row["DoublingTime_h"] else "n/a",
                round(row["R2_mean"], 3),
            ]
            for _, row in agg.iterrows()
        ]
        _fill_table(
            self.results_table,
            ["Condition", "N", "Mu mean [1/h]", "Mu std [1/h]", "Doubling time [h]", "R2 mean"],
            rows,
        )

    def save_to_excel(self) -> None:
        label = self.experiment_combo.currentText()
        exp = self.manager.experiments.get(label)
        if not exp or self.results_df is None or self.results_df.empty:
            QMessageBox.information(self, "Nothing to save", "No growth-rate results to save yet.")
            return

        channel_name = self.channel_combo.currentText()
        metric = self.metric_combo.currentText()
        calibration = CALIBRATION_LABELS[self.calibration_combo.currentText()]
        col_prefix = f"{channel_name}_{metric}_{calibration}"
        if self.volume_correction_cb.isChecked():
            col_prefix += "_volcorr"
        has_curves = self.curves_df is not None and not self.curves_df.empty
        defaults = {
            "sheet_name": writer.safe_sheet_name(f"{channel_name}_{metric}_Calibrated"),
            "mu_col": f"GrowthRate_{col_prefix}_1_h",
            "doubling_col": f"DoublingTime_{col_prefix}_h",
            "r2_col": f"R2_{col_prefix}",
        }
        dialog = SaveNamesDialog(self, defaults, show_sheet_name=has_curves)
        if dialog.exec() != QDialog.Accepted:
            return
        names = dialog.names(defaults)

        reply = QMessageBox.question(
            self,
            "Overwrite Excel file?",
            f"This will modify:\n{exp.path}\n\n"
            "A sheet with the calibrated signal (if calibration is enabled) and new columns in "
            "OfflineData with the growth-rate results will be added/updated. Continue?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        try:
            if has_curves:
                sheet_name = writer.safe_sheet_name(names["sheet_name"])
                writer.save_calibrated_channel(exp.path, sheet_name, self.curves_df)

            mu_map = dict(zip(self.results_df["Well"], self.results_df["Mu"]))
            dt_map = dict(zip(self.results_df["Well"], self.results_df["DoublingTime_h"]))
            r2_map = dict(zip(self.results_df["Well"], self.results_df["R2"]))
            writer.save_offline_columns(
                exp.path,
                "OfflineData",
                {
                    names["mu_col"]: mu_map,
                    names["doubling_col"]: dt_map,
                    names["r2_col"]: r2_map,
                },
            )
        except PermissionError:
            QMessageBox.critical(
                self, "Save failed", "Could not write the file - make sure it isn't open in Excel, then try again."
            )
            return
        except Exception as exc:  # noqa: BLE001 - surface any write error to the user
            QMessageBox.critical(self, "Save failed", str(exc))
            return

        try:
            new_label = self.panel.reload_experiment(label)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Reload failed", f"Saved successfully but failed to reload: {exc}")
            return
        QMessageBox.information(self, "Saved", "Growth-rate results were saved to the Excel file.")
        if new_label:
            self.experiment_combo.setCurrentText(new_label)


class OurSaveDialog(QDialog):
    """Lets the user choose the sheet/column names for saved OUR results."""

    FIELDS = (
        ("sheet_name", "OUR curve sheet name"),
        ("mean_col", "Mean OUR column name"),
        ("max_col", "Max OUR column name"),
        ("cum_col", "Cumulative uptake column name"),
    )
    NORMALIZED_FIELDS = (
        ("normalized_sheet", "Normalized OUR curve sheet name"),
        ("normalized_mean_col", "Mean normalized OUR column name"),
        ("normalized_max_col", "Max normalized OUR column name"),
    )

    def __init__(self, parent, defaults: dict[str, str]):
        super().__init__(parent)
        self.setWindowTitle("Name the variables to save")
        fields = self.FIELDS + (self.NORMALIZED_FIELDS if "normalized_sheet" in defaults else ())
        self.edits = {key: QLineEdit(defaults[key]) for key, _ in fields}
        form = QFormLayout()
        for key, label in fields:
            form.addRow(label, self.edits[key])
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def names(self, defaults: dict[str, str]) -> dict[str, str]:
        return {key: edit.text().strip() or defaults[key] for key, edit in self.edits.items()}


class OxygenUptakeTab(LazyRefreshTab):
    """Estimates the oxygen uptake rate (OUR) from a dissolved-oxygen channel
    using the manufacturer's maximum OTR (digitised from the datasheet charts)
    as a function of plate type, shaking frequency and filling volume:
    OUR = OTR - dC/dt, with OTR = OTRmax * (DO_headspace - DO) / DO_saturation.
    Works on one experiment at a time so results can be written back."""

    VOLUME_SHEET_PREFIX = "Volumes sheet: "
    VOLUME_LAYOUT = "Layout start volume"
    VOLUME_FIXED = "Fixed value"
    SHAKER_FIXED = "Fixed value"
    HEADSPACE_AIR = "Air (constant = saturation)"
    NORMALIZATION_NONE = "None"
    NORMALIZATION_OD = "OD"
    NORMALIZATION_CELLS = "Cells/mL"
    NORMALIZATION_BACKSCATTER = "Backscatter"
    BIOMASS_SELECT = "Select biomass channel..."

    def __init__(self, panel: ExperimentsPanel, manager: DatasetManager):
        super().__init__()
        self.panel = panel
        self.manager = manager
        self.dataset = None
        self.curves_df = None
        self.results_df = None
        self._span_selector = None
        self.canvas = PlotCanvas()
        self.results_table = QTableWidget()
        self.warning_label = QLabel()
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color: #b00020;")

        self.experiment_combo = QComboBox()
        self.experiment_combo.currentTextChanged.connect(self._on_experiment_changed)
        self.channel_combo = QComboBox()
        self.channel_combo.currentTextChanged.connect(self._update_metrics)
        self.metric_combo = QComboBox()
        self.metric_combo.currentTextChanged.connect(self._recompute_and_draw)

        self.plate_combo = QComboBox()
        self.plate_combo.addItems(list(otr.PLATE_LABELS))
        self.plate_combo.currentTextChanged.connect(self._recompute_and_draw)

        self.do_sat_spin = QDoubleSpinBox()
        self.do_sat_spin.setRange(0.1, 1000.0)
        self.do_sat_spin.setDecimals(2)
        self.do_sat_spin.setValue(otr.DEFAULT_DO_SATURATION)
        self.do_sat_spin.valueChanged.connect(self._recompute_and_draw)

        self.volume_combo = QComboBox()
        self.volume_combo.currentTextChanged.connect(self._on_source_changed)
        self.volume_spin = QDoubleSpinBox()
        self.volume_spin.setRange(1.0, 100_000.0)
        self.volume_spin.setDecimals(0)
        self.volume_spin.setValue(1500)
        self.volume_spin.setSuffix(" \u00b5L")
        self.volume_spin.valueChanged.connect(self._recompute_and_draw)

        self.shaker_combo = QComboBox()
        self.shaker_combo.currentTextChanged.connect(self._on_source_changed)
        self.rpm_spin = QDoubleSpinBox()
        self.rpm_spin.setRange(1.0, 5000.0)
        self.rpm_spin.setDecimals(0)
        self.rpm_spin.setValue(800)
        self.rpm_spin.setSuffix(" rpm")
        self.rpm_spin.valueChanged.connect(self._recompute_and_draw)

        self.headspace_combo = QComboBox()
        self.headspace_combo.currentTextChanged.connect(self._recompute_and_draw)

        self.csat_spin = QDoubleSpinBox()
        self.csat_spin.setRange(0.0, 5.0)
        self.csat_spin.setDecimals(4)
        self.csat_spin.setSpecialValueText("auto (from temperature)")
        self.csat_spin.valueChanged.connect(self._recompute_and_draw)

        self.smooth_spin = QSpinBox()
        self.smooth_spin.setRange(1, 99)
        self.smooth_spin.setValue(5)
        self.smooth_spin.valueChanged.connect(self._recompute_and_draw)

        self.normalization_combo = QComboBox()
        self.normalization_combo.addItems(
            [self.NORMALIZATION_NONE, self.NORMALIZATION_OD, self.NORMALIZATION_CELLS, self.NORMALIZATION_BACKSCATTER]
        )
        self.biomass_channel_combo = QComboBox()
        self.biomass_metric_combo = QComboBox()
        self.biomass_min_spin = QDoubleSpinBox()
        self.biomass_min_spin.setRange(0.0, 1e15)
        self.biomass_min_spin.setDecimals(6)
        self.normalization_combo.currentTextChanged.connect(self._on_normalization_changed)
        self.biomass_channel_combo.currentTextChanged.connect(self._update_biomass_metrics)
        self.biomass_metric_combo.currentTextChanged.connect(self._recompute_and_draw)
        self.biomass_min_spin.valueChanged.connect(self._recompute_and_draw)

        self.t1_spin = QDoubleSpinBox()
        self.t2_spin = QDoubleSpinBox()
        for spin in (self.t1_spin, self.t2_spin):
            spin.setRange(0.0, 10_000.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.5)
            spin.valueChanged.connect(self._recompute_and_draw)
        self.t2_spin.blockSignals(True)
        self.t2_spin.setValue(10.0)
        self.t2_spin.blockSignals(False)

        self.legend_fields = LegendFieldsWidget()
        self.legend_fields.changed.connect(self._recompute_and_draw)
        self.conditions_list = ConditionListWidget()
        self.conditions_list.changed.connect(self._recompute_and_draw)

        save_btn = QPushButton("Save to Excel...")
        save_btn.clicked.connect(self.save_to_excel)

        controls = QVBoxLayout()
        for text, widget in (
            ("Experiment", self.experiment_combo),
            ("DO channel", self.channel_combo),
            ("Metric", self.metric_combo),
            ("Plate type", self.plate_combo),
            ("DO at air saturation [%]", self.do_sat_spin),
            ("Filling volume source", self.volume_combo),
        ):
            controls.addWidget(QLabel(text))
            controls.addWidget(widget)
        controls.addWidget(self.volume_spin)
        controls.addWidget(QLabel("Shaking frequency source"))
        controls.addWidget(self.shaker_combo)
        controls.addWidget(self.rpm_spin)
        for text, widget in (
            ("Headspace O\u2082 source", self.headspace_combo),
            ("O\u2082 solubility C* [mmol/L]", self.csat_spin),
            ("DO smoothing [points]", self.smooth_spin),
        ):
            controls.addWidget(QLabel(text))
            controls.addWidget(widget)
        for text, widget in (
            ("Normalize OUR by", self.normalization_combo),
            ("Biomass channel / derived sheet", self.biomass_channel_combo),
            ("Biomass metric", self.biomass_metric_combo),
            ("Minimum biomass (exclusive)", self.biomass_min_spin),
        ):
            controls.addWidget(QLabel(text))
            controls.addWidget(widget)
        self.biomass_help = QLabel(
            "Select a matching per-well time series. Cells must be in cells/mL. "
            "Backscatter normalization is an estimate, not per-cell uptake."
        )
        self.biomass_help.setWordWrap(True)
        controls.addWidget(self.biomass_help)
        window_row = QHBoxLayout()
        window_row.addWidget(QLabel("Window start [h]"))
        window_row.addWidget(self.t1_spin)
        window_row.addWidget(QLabel("end [h]"))
        window_row.addWidget(self.t2_spin)
        controls.addLayout(window_row)
        controls.addWidget(QLabel("(drag on the DO plot to set the window)"))
        controls.addWidget(QLabel("Show in legend"))
        controls.addWidget(self.legend_fields)
        controls.addWidget(QLabel("Conditions"))
        controls.addWidget(_with_select_clear(self.conditions_list))
        controls.addWidget(save_btn)
        controls_widget = QWidget()
        controls_widget.setLayout(controls)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls_widget)
        scroll.setMinimumWidth(280)

        right = QVBoxLayout()
        right.addWidget(self.canvas, stretch=3)
        right.addWidget(self.warning_label)
        right.addWidget(QLabel("Oxygen uptake by condition"))
        right.addWidget(self.results_table, stretch=1)
        right_widget = QWidget()
        right_widget.setLayout(right)

        splitter = QSplitter()
        splitter.addWidget(scroll)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

        panel.changed.connect(self._on_experiments_changed)
        self._on_normalization_changed()

    def refresh(self) -> None:
        _set_combo_items(self.experiment_combo, self.manager.labels())
        self._on_experiment_changed()

    def _experiments(self) -> list[tuple[str, object]]:
        return [(self.experiment_combo.currentText(), self.dataset)] if self.dataset is not None else []

    def _process_columns(self) -> list[str]:
        pdf = getattr(self.dataset, "process_data", None)
        if pdf is None or pdf.empty:
            return []
        return [c for c in pdf.columns if c not in ("Cycle", "Time_h")]

    def _on_experiment_changed(self) -> None:
        label = self.experiment_combo.currentText()
        self.dataset = self.manager.get(label) if label else None
        experiments = self._experiments()
        channels = available_channel_names(experiments)
        _set_combo_items(self.channel_combo, channels)
        _set_combo_items(self.biomass_channel_combo, [self.BIOMASS_SELECT] + channels)
        _set_combo_items(
            self.biomass_metric_combo,
            available_metrics(experiments, "channel_data", self.biomass_channel_combo.currentText()),
        )
        do_like = [c for c in channels if c.strip().upper() in ("DO", "PH/DO") or c.strip().upper().startswith("DO")]
        if do_like and self.channel_combo.currentText() not in do_like:
            self.channel_combo.blockSignals(True)
            self.channel_combo.setCurrentText(do_like[0])
            self.channel_combo.blockSignals(False)

        self.plate_combo.blockSignals(True)
        if self.dataset is not None:
            detected = otr.detect_plate(self.dataset)
            self.plate_combo.setCurrentText(next(k for k, v in otr.PLATE_LABELS.items() if v == detected))
        self.plate_combo.blockSignals(False)

        process_cols = self._process_columns()
        volume_metrics = available_metrics(experiments, "volumes")
        _set_combo_items(
            self.volume_combo,
            [self.VOLUME_SHEET_PREFIX + m for m in volume_metrics] + [self.VOLUME_LAYOUT, self.VOLUME_FIXED],
        )
        preferred_volume = self.VOLUME_SHEET_PREFIX + "TotalWellVolume"
        if preferred_volume in [self.volume_combo.itemText(i) for i in range(self.volume_combo.count())]:
            self.volume_combo.setCurrentText(preferred_volume)
        _set_combo_items(self.shaker_combo, process_cols + [self.SHAKER_FIXED])
        shaker_guess = next((c for c in process_cols if "shak" in c.lower()), None)
        self.shaker_combo.setCurrentText(shaker_guess or self.SHAKER_FIXED)
        _set_combo_items(self.headspace_combo, [self.HEADSPACE_AIR] + process_cols)
        self.headspace_combo.setCurrentText(self.HEADSPACE_AIR)
        self._update_metrics()

    def _on_normalization_changed(self) -> None:
        enabled = self.normalization_combo.currentText() != self.NORMALIZATION_NONE
        self.biomass_channel_combo.setEnabled(enabled)
        self.biomass_metric_combo.setEnabled(enabled)
        self.biomass_min_spin.setEnabled(enabled)
        self._recompute_and_draw()

    def _update_biomass_metrics(self) -> None:
        metrics = available_metrics(self._experiments(), "channel_data", self.biomass_channel_combo.currentText())
        _set_combo_items(self.biomass_metric_combo, metrics)
        self._recompute_and_draw()

    def _normalized_label(self) -> str | None:
        mode = self.normalization_combo.currentText()
        if mode == self.NORMALIZATION_OD:
            return "OUR / OD [mmol/L/h/OD]"
        if mode == self.NORMALIZATION_CELLS:
            return "OUR / cell [pmol/cell/h]"
        if mode == self.NORMALIZATION_BACKSCATTER:
            return "OUR / backscatter [mmol/L/h/unit]"
        return None

    def _update_metrics(self) -> None:
        experiments = self._experiments()
        _set_combo_items(self.metric_combo, available_metrics(experiments, "channel_data", self.channel_combo.currentText()))
        self.conditions_list.set_items(available_conditions(experiments))
        self._on_source_changed()

    def _on_source_changed(self) -> None:
        self.volume_spin.setVisible(self.volume_combo.currentText() == self.VOLUME_FIXED)
        self.rpm_spin.setVisible(self.shaker_combo.currentText() == self.SHAKER_FIXED)
        self._recompute_and_draw()

    def _clear_results(self, message: str = "") -> None:
        self.canvas.figure.clf()
        self.canvas.redraw()
        self.results_table.clear()
        self.results_table.setRowCount(0)
        self.results_table.setColumnCount(0)
        self.warning_label.setText(message)

    def _volume_function(self):
        ds = self.dataset
        source = self.volume_combo.currentText()
        if source == self.VOLUME_FIXED:
            fixed = self.volume_spin.value()
            return lambda well, t: np.full(t.shape, fixed)
        if source == self.VOLUME_LAYOUT:
            def from_layout(well, t):
                try:
                    return np.full(t.shape, float(ds.layout.loc[well, "start_volume"]))
                except (KeyError, TypeError, ValueError):
                    return None
            return from_layout
        metric = source[len(self.VOLUME_SHEET_PREFIX):]
        vol = ds.volumes[ds.volumes["Metric"] == metric] if ds.volumes is not None else None
        series = {}
        if vol is not None and not vol.empty:
            for well, g in vol.dropna(subset=["Value"]).groupby("Well"):
                g = g.drop_duplicates("Time_h").sort_values("Time_h")
                series[well] = (g["Time_h"].to_numpy(float), g["Value"].to_numpy(float))

        def from_sheet(well, t):
            if well not in series or len(series[well][0]) == 0:
                return None
            return np.interp(t, *series[well])
        return from_sheet

    def _process_profile(self, column: str):
        pdf = self.dataset.process_data
        s = pdf[["Time_h", column]].dropna()
        if s.empty:
            return None
        return s["Time_h"].to_numpy(float), s[column].to_numpy(float)

    def _recompute_and_draw(self) -> None:
        self.curves_df = None
        self.results_df = None
        if self.dataset is None:
            self._clear_results()
            return
        df = resolve_channel_dataframe(self.dataset, self.channel_combo.currentText())
        metric = self.metric_combo.currentText()
        if df is None or df.empty or not metric:
            self._clear_results()
            return
        subset = df[df["Metric"] == metric]
        conditions = self.conditions_list.selected()
        wells = [w for w in sorted(subset["Well"].unique()) if self.dataset.condition_label(w) in conditions]
        if not wells:
            self._clear_results("No wells selected.")
            return

        plate = otr.PLATE_LABELS[self.plate_combo.currentText()]
        shaker = self.shaker_combo.currentText()
        rpm_profile = float(self.rpm_spin.value()) if shaker == self.SHAKER_FIXED else self._process_profile(shaker)
        if rpm_profile is None:
            self._clear_results("The selected shaker variable has no data.")
            return
        headspace = self.headspace_combo.currentText()
        headspace_profile = None if headspace == self.HEADSPACE_AIR else self._process_profile(headspace)

        c_sat = self.csat_spin.value()
        if c_sat <= 0:
            temp = None
            pdf = self.dataset.process_data
            if pdf is not None and "Temp" in pdf.columns and pdf["Temp"].notna().any():
                temp = float(pdf["Temp"].mean())
            c_sat = otr.oxygen_solubility_mmol_l(temp if temp is not None else 25.0)

        t1, t2 = self.t1_spin.value(), self.t2_spin.value()
        do_sat = self.do_sat_spin.value()
        self.curves_df, self.results_df = otr.compute_our(
            subset,
            plate,
            t1,
            t2,
            wells=wells,
            do_sat=do_sat,
            rpm_profile=rpm_profile,
            volume_for_well=self._volume_function(),
            headspace_profile=headspace_profile,
            c_sat_mmol_l=c_sat,
            smooth_points=self.smooth_spin.value(),
        )
        normalized_label = self._normalized_label()
        if normalized_label:
            biomass = resolve_channel_dataframe(self.dataset, self.biomass_channel_combo.currentText())
            if biomass is None or biomass.empty or not self.biomass_metric_combo.currentText():
                biomass = pd.DataFrame(columns=["Well", "Time_h", "Value"])
            else:
                biomass = biomass[biomass["Metric"] == self.biomass_metric_combo.currentText()]
            self.curves_df, self.results_df = otr.normalize_our(
                self.curves_df,
                self.results_df,
                biomass,
                per_cell=self.normalization_combo.currentText() == self.NORMALIZATION_CELLS,
                minimum=self.biomass_min_spin.value(),
            )
        draw_our_preview(
            self.canvas.figure,
            self.curves_df,
            self.dataset,
            t1,
            t2,
            do_sat,
            legend_fields=self.legend_fields.selected(),
            normalized_label=normalized_label,
        )
        if self.canvas.figure.axes:
            self._attach_span_selector(self.canvas.figure.axes[0])
        self.canvas.redraw()
        self._update_results_table()
        self._update_warning(plate)

    def _update_warning(self, plate: str) -> None:
        messages = []
        if self.curves_df is not None and not self.curves_df.empty:
            nan_share = self.curves_df["OTRmax"].isna().mean()
            if nan_share > 0:
                rng = otr.chart_range(plate)["rpm"]
                messages.append(
                    f"{nan_share:.0%} of points have no OTR (volume missing or shaking outside the charted "
                    f"{rng[0]}\u2013{rng[1]} rpm) and are excluded."
                )
        if self.results_df is not None and not self.results_df.empty:
            outside = self.results_df["PctOutsideChart"].mean()
            if outside > 0:
                rng = otr.chart_range(plate)["volume"]
                messages.append(
                    f"{outside:.0f}% of the window lies outside the manufacturer's OTR chart (volumes "
                    f"{rng[0]}\u2013{rng[1]} \u00b5L); OTR is extrapolated there \u2013 treat OUR as indicative only."
                )
            max_do = self.curves_df["DO"].max()
            if max_do > 1.5 * self.do_sat_spin.value():
                messages.append(
                    "DO exceeds 150% of the saturation value: check the saturation setting and headspace O\u2082 source."
                )
        if self._normalized_label() and self.curves_df is not None and not self.curves_df.empty:
            curves = self.curves_df
            window = (
                (curves["Time_h"] >= self.t1_spin.value())
                & (curves["Time_h"] <= self.t2_spin.value())
                & np.isfinite(curves["OUR"])
            )
            total = int(window.sum())
            missing = int((window & ~np.isfinite(curves["NormalizedOUR"])).sum())
            if missing:
                messages.append(
                    f"{missing}/{total} window points cannot be normalized: biomass is missing, outside its "
                    "measured time range, or at/below the minimum. At least two valid points per well are "
                    "needed for normalized summaries."
                )
        self.warning_label.setText("\n".join(messages))

    def _attach_span_selector(self, ax) -> None:
        self._span_selector = SpanSelector(
            ax, self._on_span_selected, "horizontal", useblit=True, props=dict(alpha=0.2, facecolor="tab:blue")
        )

    def _on_span_selected(self, xmin: float, xmax: float) -> None:
        if xmax - xmin < 1e-6:
            return
        self.t1_spin.blockSignals(True)
        self.t2_spin.blockSignals(True)
        self.t1_spin.setValue(round(xmin, 2))
        self.t2_spin.setValue(round(xmax, 2))
        self.t1_spin.blockSignals(False)
        self.t2_spin.blockSignals(False)
        self._recompute_and_draw()

    def _update_results_table(self) -> None:
        if self.results_df is None or self.results_df.empty:
            self.results_table.clear()
            self.results_table.setRowCount(0)
            self.results_table.setColumnCount(0)
            return
        agg = otr.aggregate_our_by_condition(self.results_df, self.dataset)
        rows = [
            [
                r["Legend"],
                int(r["N"]),
                round(r["MeanOUR_mean"], 3),
                round(r["MeanOUR_std"], 3),
                round(r["MaxOUR_mean"], 3),
                round(r["CumulativeUptake_mean"], 2),
                f"{r['PctOutsideChart']:.0f}%",
            ]
            for _, r in agg.iterrows()
        ]
        headers = ["Condition", "N", "Mean OUR [mmol/L/h]", "Std", "Max OUR [mmol/L/h]", "Cumulative [mmol/L]", "Outside chart"]
        if self._normalized_label():
            headers += ["Normalized N", f"Mean {self._normalized_label()}", "Normalized std", "Max normalized mean"]
            for row, (_, result) in zip(rows, agg.iterrows()):
                def display(value):
                    return f"{value:.4g}" if np.isfinite(value) else None
                row.extend([
                    int(result["NormalizedN"]),
                    display(result["MeanNormalizedOUR_mean"]),
                    display(result["MeanNormalizedOUR_std"]),
                    display(result["MaxNormalizedOUR_mean"]),
                ])
        _fill_table(
            self.results_table,
            headers,
            rows,
        )

    def save_to_excel(self) -> None:
        label = self.experiment_combo.currentText()
        exp = self.manager.experiments.get(label)
        if not exp or self.results_df is None or self.results_df.empty:
            QMessageBox.information(self, "Nothing to save", "No oxygen-uptake results to save yet.")
            return
        base = f"{self.channel_combo.currentText()}_{self.metric_combo.currentText()}"
        defaults = {
            "sheet_name": writer.safe_sheet_name(f"{base}_OUR"),
            "mean_col": f"MeanOUR_{base}_mmol_L_h",
            "max_col": f"MaxOUR_{base}_mmol_L_h",
            "cum_col": f"CumulativeO2Uptake_{base}_mmol_L",
        }
        normalized = self._normalized_label() is not None
        if normalized:
            mode = self.normalization_combo.currentText().replace("/", "_")
            biomass = f"{self.biomass_channel_combo.currentText()}_{self.biomass_metric_combo.currentText()}"
            unit = "pmol_cell_h" if self.normalization_combo.currentText() == self.NORMALIZATION_CELLS else "mmol_L_h_unit"
            defaults.update({
                "normalized_sheet": writer.safe_sheet_name(f"OURnorm_{mode}_{self.biomass_channel_combo.currentText()}_{base}"),
                "normalized_mean_col": f"MeanOURnorm_{mode}_{base}_{biomass}_{unit}",
                "normalized_max_col": f"MaxOURnorm_{mode}_{base}_{biomass}_{unit}",
            })
        dialog = OurSaveDialog(self, defaults)
        if dialog.exec() != QDialog.Accepted:
            return
        names = dialog.names(defaults)
        if normalized and writer.safe_sheet_name(names["sheet_name"]).casefold() == writer.safe_sheet_name(names["normalized_sheet"]).casefold():
            QMessageBox.warning(self, "Invalid names", "The OUR and normalized OUR sheets must have different names.")
            return
        columns = [names["mean_col"], names["max_col"], names["cum_col"]]
        if normalized:
            columns += [names["normalized_mean_col"], names["normalized_max_col"]]
        if len(set(columns)) != len(columns):
            QMessageBox.warning(self, "Invalid names", "Each result column must have a different name.")
            return
        reply = QMessageBox.question(
            self,
            "Overwrite Excel file?",
            f"This will modify:\n{exp.path}\n\nOUR curve sheets and columns in OfflineData will be "
            "added/updated, including normalized results if selected. Continue?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        try:
            writer.save_calibrated_channel(
                exp.path, writer.safe_sheet_name(names["sheet_name"]), self.curves_df, value_col="OUR"
            )
            res = self.results_df
            offline_columns = {
                names["mean_col"]: dict(zip(res["Well"], res["MeanOUR"])),
                names["max_col"]: dict(zip(res["Well"], res["MaxOUR"])),
                names["cum_col"]: dict(zip(res["Well"], res["CumulativeUptake"])),
            }
            if normalized:
                writer.save_calibrated_channel(
                    exp.path, writer.safe_sheet_name(names["normalized_sheet"]), self.curves_df, value_col="NormalizedOUR"
                )
                offline_columns[names["normalized_mean_col"]] = dict(zip(res["Well"], res["MeanNormalizedOUR"]))
                offline_columns[names["normalized_max_col"]] = dict(zip(res["Well"], res["MaxNormalizedOUR"]))
            writer.save_offline_columns(
                exp.path,
                "OfflineData",
                offline_columns,
            )
        except PermissionError:
            QMessageBox.critical(
                self, "Save failed", "Could not write the file - make sure it isn't open in Excel, then try again."
            )
            return
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        try:
            new_label = self.panel.reload_experiment(label)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Reload failed", f"Saved successfully but failed to reload: {exc}")
            return
        QMessageBox.information(self, "Saved", "Oxygen-uptake results were saved to the Excel file.")
        if new_label:
            self.experiment_combo.setCurrentText(new_label)


class StatisticsTab(LazyRefreshTab):
    """Compares replicate groups on one offline variable: omnibus tests plus
    pairwise post-hoc comparisons with multiple-testing correction."""

    def __init__(self, panel: ExperimentsPanel):
        super().__init__()
        self.panel = panel
        self.experiments: list[tuple[str, object]] = []
        self.summary_df = self.omnibus_df = self.pairwise_df = None
        self.canvas = PlotCanvas()
        self.summary_table = QTableWidget()
        self.omnibus_table = QTableWidget()
        self.pairwise_table = QTableWidget()
        self.note_label = QLabel()
        self.note_label.setWordWrap(True)

        self.metric_combo = QComboBox()
        self.metric_combo.currentTextChanged.connect(self.update_stats)
        self.method_combo = QComboBox()
        self.method_combo.addItems(list(stats.POSTHOC_METHODS))
        self.method_combo.currentTextChanged.connect(self._on_method_changed)
        self.correction_combo = QComboBox()
        self.correction_combo.addItems(list(stats.CORRECTIONS))
        self.correction_combo.currentTextChanged.connect(self.update_stats)
        self.control_combo = QComboBox()
        self.control_combo.currentTextChanged.connect(self.update_stats)
        self.legend_fields = LegendFieldsWidget()
        self.legend_fields.changed.connect(self.update_stats)
        self.conditions_list = ConditionListWidget()
        self.conditions_list.changed.connect(self.update_stats)
        export_btn = QPushButton("Export tables to Excel...")
        export_btn.clicked.connect(self.export_tables)

        controls = QVBoxLayout()
        for text, widget in (
            ("Offline variable", self.metric_combo),
            ("Post-hoc test", self.method_combo),
            ("p-value correction", self.correction_combo),
            ("Control group (Dunnett)", self.control_combo),
            ("Show in legend", self.legend_fields),
        ):
            controls.addWidget(QLabel(text))
            controls.addWidget(widget)
        controls.addWidget(QLabel("Conditions"))
        controls.addWidget(_with_select_clear(self.conditions_list))
        controls.addWidget(export_btn)
        controls_widget = QWidget()
        controls_widget.setLayout(controls)

        tables = QTabWidget()
        tables.addTab(self.pairwise_table, "Pairwise comparisons")
        tables.addTab(self.omnibus_table, "Omnibus tests")
        tables.addTab(self.summary_table, "Group summary")
        right = QVBoxLayout()
        right.addWidget(self.canvas, stretch=3)
        right.addWidget(self.note_label)
        right.addWidget(tables, stretch=2)
        right_widget = QWidget()
        right_widget.setLayout(right)

        splitter = QSplitter()
        splitter.addWidget(controls_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

        self._on_method_changed(update=False)
        panel.changed.connect(self._on_experiments_changed)

    def refresh(self) -> None:
        self.experiments = self.panel.checked_experiments()
        _set_combo_items(self.metric_combo, available_metrics(self.experiments, "offline"))
        self.conditions_list.set_items(available_conditions(self.experiments))
        self.update_stats()

    def _on_method_changed(self, *_, update: bool = True) -> None:
        method = self.method_combo.currentText()
        self.control_combo.setEnabled(method.startswith("Dunnett"))
        self.correction_combo.setEnabled(not (method == "Tukey HSD" or method.startswith("Dunnett")))
        if update:
            self.update_stats()

    def _collect(self) -> pd.DataFrame:
        metric = self.metric_combo.currentText()
        multi = len(self.experiments) > 1
        conditions = self.conditions_list.selected()
        frames = []
        for label, ds in self.experiments:
            df = ds.offline
            if df is None or df.empty or not metric:
                continue
            sub = df[df["Metric"] == metric]
            if sub.empty:
                continue
            sub = with_treatment(sub, ds, self.legend_fields.selected())
            sub = sub[sub["ConditionLabel"].isin(conditions)]
            if sub.empty:
                continue
            frames.append(
                pd.DataFrame(
                    {
                        "Group": [f"{label} | {g}" if multi else g for g in sub["Legend"]],
                        "Well": sub["Well"].to_numpy(),
                        "Value": sub["Value"].to_numpy(),
                    }
                )
            )
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["Group", "Well", "Value"])

    def _clear(self, message: str) -> None:
        self.canvas.figure.clf()
        self.canvas.redraw()
        for table in (self.summary_table, self.omnibus_table, self.pairwise_table):
            table.clear()
            table.setRowCount(0)
            table.setColumnCount(0)
        self.note_label.setText(message)
        self.summary_df = self.omnibus_df = self.pairwise_df = None

    @staticmethod
    def _fmt(value) -> object:
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return "n/a"
            return f"{value:.4g}"
        return value

    def _fill(self, table: QTableWidget, df: pd.DataFrame) -> None:
        _fill_table(table, list(df.columns), [[self._fmt(v) for v in row] for row in df.itertuples(index=False)])

    def update_stats(self) -> None:
        data = self._collect().dropna(subset=["Value"])
        if data.empty:
            self._clear("No offline data for the current selection.")
            return
        groups = list(dict.fromkeys(data["Group"]))
        self.control_combo.blockSignals(True)
        current = self.control_combo.currentText()
        self.control_combo.clear()
        self.control_combo.addItems(groups)
        self.control_combo.setCurrentText(current if current in groups else groups[0])
        self.control_combo.blockSignals(False)

        if len(groups) < 2:
            self._clear("Select at least two groups to compare.")
            return
        method = self.method_combo.currentText()
        self.summary_df = stats.group_summary(data)
        self.omnibus_df = stats.omnibus(data)
        try:
            self.pairwise_df = stats.pairwise(data, method, self.correction_combo.currentText(), self.control_combo.currentText())
        except ValueError as exc:
            self._clear(str(exc))
            return

        self._fill(self.summary_table, self.summary_df)
        self._fill(self.omnibus_table, self.omnibus_df)
        self._fill(self.pairwise_table, self.pairwise_df)

        samples = {g: v["Value"].to_numpy(float) for g, v in data.groupby("Group", sort=False)}
        pairs = [(r["A"], r["B"], r["Significance"]) for _, r in self.pairwise_df.iterrows()]
        draw_stats_plot(self.canvas.figure, samples, pairs, self.metric_combo.currentText())
        self.canvas.redraw()

        notes = []
        small = [g for g, v in samples.items() if len(v) < 3]
        if small:
            notes.append(f"{len(small)} group(s) have fewer than 3 replicates \u2013 tests have little power and normality cannot be checked.")
        if any(len(v) < 2 for v in samples.values()):
            notes.append("Groups with a single well cannot be tested (shown as n/a).")
        notes.append("Wells are treated as independent replicates. Significance: * p<0.05, ** p<0.01, *** p<0.001, ns = not significant.")
        self.note_label.setText("\n".join(notes))

    def export_tables(self) -> None:
        if self.pairwise_df is None:
            QMessageBox.information(self, "Nothing to export", "No statistics to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export statistics", "statistics.xlsx", "Excel Files (*.xlsx)")
        if not path:
            return
        try:
            with pd.ExcelWriter(path) as xw:
                self.summary_df.to_excel(xw, sheet_name="Group summary", index=False)
                self.omnibus_df.to_excel(xw, sheet_name="Omnibus", index=False)
                self.pairwise_df.to_excel(xw, sheet_name="Pairwise", index=False)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export failed", str(exc))


class MetadataTab(LazyRefreshTab):
    def __init__(self, panel: ExperimentsPanel, manager: DatasetManager):
        super().__init__()
        self.panel = panel
        self.manager = manager

        self.experiment_combo = QComboBox()
        self.experiment_combo.currentTextChanged.connect(self.show_experiment)

        self.plate_mode_label = QLabel()
        self.meta_table = QTableWidget()
        self.channel_table = QTableWidget()
        self.layout_table = QTableWidget()

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Experiment"))
        layout.addWidget(self.experiment_combo)
        layout.addWidget(self.plate_mode_label)
        layout.addWidget(QLabel("Metadata"))
        layout.addWidget(self.meta_table)
        layout.addWidget(QLabel("Channel assignment"))
        layout.addWidget(self.channel_table)
        layout.addWidget(QLabel("Plate layout"))
        layout.addWidget(self.layout_table)

        panel.changed.connect(self._on_experiments_changed)

    def refresh(self) -> None:
        _set_combo_items(self.experiment_combo, self.manager.labels())
        self.show_experiment()

    def show_experiment(self) -> None:
        label = self.experiment_combo.currentText()
        dataset = self.manager.get(label) if label else None
        if dataset is None:
            self.plate_mode_label.setText("")
            for table in (self.meta_table, self.channel_table, self.layout_table):
                table.clear()
                table.setRowCount(0)
                table.setColumnCount(0)
            return

        mtp_type = dataset.metadata.get("MTP Type", "?")
        if dataset.plate_mode == "microfluidic":
            mode_text = f"Plate: {mtp_type}  \u2192  microfluidic (rows A/B are feed reservoirs)"
        elif dataset.plate_mode == "batch":
            mode_text = f"Plate: {mtp_type}  \u2192  batch (all wells are cultivation wells)"
        else:
            mode_text = f"Plate: {mtp_type}  \u2192  unknown mode (treated as batch)"
        self.plate_mode_label.setText(mode_text)

        _fill_table(self.meta_table, ["Key", "Value"], [[k, v] for k, v in dataset.metadata.items()])
        _fill_table(
            self.channel_table,
            ["Channel", "Name", "Gain", "Calibration"],
            [[n, c.name, c.gain, c.calibration] for n, c in sorted(dataset.channels.items())],
        )
        layout_df = dataset.layout.reset_index()
        _fill_table(self.layout_table, list(layout_df.columns), layout_df.values.tolist())


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BioLector XT Data Viewer")
        self.resize(1200, 800)

        self.manager = DatasetManager()
        self.experiments_panel = ExperimentsPanel(self.manager)

        tabs = QTabWidget()
        tabs.addTab(ChannelsTab(self.experiments_panel), "Channels")
        tabs.addTab(VolumesTab(self.experiments_panel), "Volumes")
        tabs.addTab(OfflineTab(self.experiments_panel), "Offline Data")
        tabs.addTab(ProcessTab(self.experiments_panel), "Process Data")
        tabs.addTab(GrowthRateTab(self.experiments_panel, self.manager), "Growth Rate")
        tabs.addTab(OxygenUptakeTab(self.experiments_panel, self.manager), "Oxygen Uptake")
        tabs.addTab(StatisticsTab(self.experiments_panel), "Statistics")
        tabs.addTab(MetadataTab(self.experiments_panel, self.manager), "Metadata")

        splitter = QSplitter()
        splitter.addWidget(self.experiments_panel)
        splitter.addWidget(tabs)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([250, 950])

        container = QWidget()
        layout = QHBoxLayout(container)
        layout.addWidget(splitter)
        self.setCentralWidget(container)


def main() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
