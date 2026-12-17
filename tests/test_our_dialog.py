import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from biolector_tool.app import OurSaveDialog


class OurSaveDialogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_normalized_names_are_returned_with_original_names(self):
        defaults = {
            "sheet_name": "OUR",
            "mean_col": "Mean",
            "max_col": "Max",
            "cum_col": "Cumulative",
            "normalized_sheet": "Normalized",
            "normalized_mean_col": "NormalizedMean",
            "normalized_max_col": "NormalizedMax",
        }
        dialog = OurSaveDialog(None, defaults)
        dialog.edits["normalized_sheet"].setText("Custom")
        self.assertEqual(dialog.names(defaults), {**defaults, "normalized_sheet": "Custom"})


if __name__ == "__main__":
    unittest.main()
