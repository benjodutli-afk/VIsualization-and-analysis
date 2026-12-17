import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openpyxl
import pandas as pd
from matplotlib.figure import Figure

from biolector_tool import otr, writer
from biolector_tool.plotting import draw_our_preview


class NormalizedOurTest(unittest.TestCase):
    def setUp(self):
        self.curves = pd.DataFrame({
            "Well": ["A01"] * 5 + ["A02"] * 5,
            "Time_h": [0., 1., 2., 3., 4.] * 2,
            "OUR": [4., 4., 6., 8., 10.] * 2,
            "DO": [10.] * 10,
            "InChart": [True] * 10,
        })
        self.results = pd.DataFrame({
            "Well": ["A01", "A02"],
            "WindowStart_h": [0., 0.],
            "WindowEnd_h": [4., 4.],
            "MeanOUR": [6.4, 6.4],
            "MaxOUR": [10., 10.],
            "CumulativeUptake": [24., 24.],
            "PctOutsideChart": [0., 0.],
        })
        self.biomass = pd.DataFrame({
            "Well": ["A01", "A01", "A02", "A02"],
            "Time_h": [1., 3., 1., 3.],
            "Value": [1., 3., 0., 0.],
        })

    def test_interpolates_by_well_and_excludes_invalid_and_outside(self):
        curves, results = otr.normalize_our(self.curves, self.results, self.biomass, minimum=1.0)
        np.testing.assert_allclose(
            curves["NormalizedOUR"].to_numpy(),
            [np.nan, np.nan, 3., 8. / 3., np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            equal_nan=True,
        )
        self.assertAlmostEqual(results.loc[0, "MeanNormalizedOUR"], (3. + 8. / 3.) / 2)
        self.assertEqual(results.loc[0, "MaxNormalizedOUR"], 3.)
        self.assertTrue(np.isnan(results.loc[1, "MeanNormalizedOUR"]))
        self.assertNotIn("NormalizedOUR", self.curves)

    def test_cells_per_ml_converted_to_pmol_per_cell(self):
        biomass = self.biomass.copy()
        biomass["Value"] = 1e8
        curves, _ = otr.normalize_our(self.curves, self.results, biomass, per_cell=True)
        self.assertAlmostEqual(curves.loc[1, "NormalizedOUR"], 0.04)
        self.assertTrue(np.isnan(curves.loc[0, "NormalizedOUR"]))

    def test_one_point_or_missing_well_does_not_create_summary(self):
        biomass = self.biomass.iloc[:1]
        curves, results = otr.normalize_our(self.curves, self.results, biomass)
        self.assertEqual(curves["NormalizedOUR"].notna().sum(), 1)
        self.assertTrue(results["MeanNormalizedOUR"].isna().all())
        empty = pd.DataFrame(columns=["Well", "Time_h", "Value"])
        curves, _ = otr.normalize_our(self.curves, self.results, empty)
        self.assertTrue(curves["NormalizedOUR"].isna().all())

    def test_plot_keeps_original_curves_and_adds_normalized_axis(self):
        curves, _ = otr.normalize_our(self.curves, self.results, self.biomass)
        dataset = SimpleNamespace(legend_label=lambda well, fields: "condition")
        fig = Figure()
        draw_our_preview(fig, curves, dataset, 0, 4, 21, normalized_label="OUR / OD")
        self.assertEqual(len(fig.axes), 3)
        self.assertEqual(fig.axes[1].get_ylabel(), "OUR [mmol/L/h]")
        self.assertEqual(fig.axes[2].get_ylabel(), "OUR / OD")

    def test_condition_summary_counts_only_wells_with_normalized_results(self):
        _, results = otr.normalize_our(self.curves, self.results, self.biomass)
        dataset = SimpleNamespace(
            treatment_for_well=lambda well: "condition",
            condition_label=lambda well: "condition",
            grouping_key=lambda well: "condition",
            legend_label=lambda well, fields: "condition",
        )
        summary = otr.aggregate_our_by_condition(results, dataset).iloc[0]
        self.assertEqual(summary["N"], 2)
        self.assertEqual(summary["NormalizedN"], 1)
        self.assertAlmostEqual(summary["MeanNormalizedOUR_mean"], results.loc[0, "MeanNormalizedOUR"])

    def test_missing_result_clears_previous_excel_value(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.xlsx"
            workbook = openpyxl.Workbook()
            sheet = workbook.active
            sheet.title = "OfflineData"
            sheet.append(["Well", "Normalized"])
            sheet.append(["A01", 42.0])
            workbook.save(path)
            workbook.close()
            writer.save_offline_columns(path, "OfflineData", {"Normalized": {"A01": np.nan}})
            workbook = openpyxl.load_workbook(path)
            self.assertIsNone(workbook["OfflineData"]["B2"].value)
            workbook.close()


if __name__ == "__main__":
    unittest.main()
