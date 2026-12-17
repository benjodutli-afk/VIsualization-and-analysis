import unittest
from types import SimpleNamespace

import pandas as pd
from matplotlib.figure import Figure

from biolector_tool.plotting import draw_timeseries


class TimeseriesLabelsTest(unittest.TestCase):
    def setUp(self):
        data = pd.DataFrame(
            {"Well": ["A01", "A01"], "Time_h": [0.0, 1.0], "Metric": ["Ch1_cal"] * 2, "Value": [1.0, 2.0]}
        )
        self.dataset = SimpleNamespace(
            channels={1: SimpleNamespace(name="Biomass G2")},
            channel_data={1: data},
            calibrated_data={"Custom derived signal": data},
            volumes=data,
            treatment_for_well=lambda well: "condition",
            condition_label=lambda well: "condition",
            grouping_key=lambda well: "condition",
            legend_label=lambda well, fields: "condition",
        )
        self.experiments = [("experiment", self.dataset)]

    def test_channel_labels_use_selected_name(self):
        for channel in ("Biomass G2", "Custom derived signal"):
            with self.subTest(channel=channel):
                fig = Figure()
                draw_timeseries(fig, self.experiments, "Ch1_cal", channel_name=channel)
                self.assertEqual(fig.axes[0].get_title(), channel)
                self.assertEqual(fig.axes[0].get_ylabel(), channel)
                self.assertEqual(len(fig.axes[0].lines), 1)

    def test_volume_labels_and_explicit_axis_label_are_preserved(self):
        fig = Figure()
        draw_timeseries(fig, self.experiments, "Ch1_cal", df_attr="volumes", y_label="Volume")
        self.assertEqual(fig.axes[0].get_title(), "Ch1_cal")
        self.assertEqual(fig.axes[0].get_ylabel(), "Volume")


if __name__ == "__main__":
    unittest.main()
