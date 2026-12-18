import io
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib
from PySide6.QtWidgets import QApplication

from biolector_tool.app import PlotCanvas
from biolector_tool.plotting import draw_process


class PlotTitleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_title_follows_plot_refresh_and_restores_new_default(self):
        plot = PlotCanvas()
        plot.title_edit.setText("My experiment")
        ax = plot.figure.subplots()
        ax.set_title("First channel")
        plot.redraw()
        self.assertEqual(ax.get_title(), "My experiment")

        plot.figure.clf()
        ax = plot.figure.subplots()
        ax.set_title("Second channel")
        plot.redraw()
        self.assertEqual(ax.get_title(), "My experiment")
        plot.title_edit.clear()
        self.assertEqual(ax.get_title(), "Second channel")

    def test_figure_title_and_saved_image_use_custom_text(self):
        plot = PlotCanvas()
        draw_process(plot.figure, [], ["Temperature", "Shaker"])
        plot.redraw()
        plot.title_edit.setText("My process")
        self.assertEqual(plot.figure.get_suptitle(), "My process")
        self.assertEqual(plot.figure.axes[0].get_title(), "")

        with matplotlib.rc_context({"svg.fonttype": "none"}):
            output = io.StringIO()
            plot.figure.savefig(output, format="svg")
        self.assertIn("My process", output.getvalue())
        plot.title_edit.clear()
        self.assertEqual(plot.figure.get_suptitle(), "Process Data")


if __name__ == "__main__":
    unittest.main()
