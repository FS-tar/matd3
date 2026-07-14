import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.plot_mappo_curriculum import (
    METRICS,
    load_curve,
    phase_ranges,
    save_combined,
    smooth_by_phase,
)


class PlotMAPPOCurriculumTest(unittest.TestCase):
    def write_curve(self, directory, method, scale):
        path = Path(directory) / "{}_curve.csv".format(method)
        fields = [
            "method", "phase", "algorithm", "global_step", "local_step",
            "reward", "coverage", "collision", "out_range", "done_steps", "run_dir",
        ]
        phases = ("base", "cbf", "angle", "speed")
        rows = []
        for phase_index, phase in enumerate(phases):
            phase_start = phase_index * 1_000_000
            for point_index, local_step in enumerate((200_000, 400_000), start=1):
                value = scale * (phase_index * 2 + point_index)
                rows.append({
                    "method": method,
                    "phase": phase,
                    "algorithm": "MAPPO",
                    "global_step": phase_start + local_step,
                    "local_step": local_step,
                    "reward": value,
                    "coverage": min(1.0, value / 10),
                    "collision": value / 100,
                    "out_range": value / 200,
                    "done_steps": 180 - value,
                    "run_dir": directory,
                })
        with path.open("w", newline="", encoding="utf-8") as file_obj:
            writer = csv.DictWriter(file_obj, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_load_smooth_and_render(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline_dir = Path(directory) / "baseline"
            ours_dir = Path(directory) / "ours"
            output_dir = Path(directory) / "figures"
            baseline_dir.mkdir()
            ours_dir.mkdir()
            self.write_curve(baseline_dir, "baseline", 1.0)
            self.write_curve(ours_dir, "ours", 1.2)

            baseline, _ = load_curve(baseline_dir, "baseline")
            ours, _ = load_curve(ours_dir, "ours")
            smoothed = smooth_by_phase(baseline, "reward", 3)

            # The first point in every new phase must not include the previous phase.
            for index in (0, 2, 4, 6):
                self.assertEqual(smoothed[index], baseline[index]["reward"])

            ranges = phase_ranges(baseline, ours)
            self.assertEqual([item[0] for item in ranges], ["base", "cbf", "angle", "speed"])
            output_dir.mkdir()
            png_path, pdf_path = save_combined(
                {"baseline": baseline, "ours": ours}, ranges, output_dir, smooth=3, dpi=80)
            self.assertGreater(png_path.stat().st_size, 0)
            self.assertGreater(pdf_path.stat().st_size, 0)
            self.assertEqual(len(METRICS), 5)


if __name__ == "__main__":
    unittest.main()
