"""Check the exported fixed-grader tables and selectively staged run status."""

import csv
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from run_state import write_json
import stampede3_report as report


class CheckpointReportTests(unittest.TestCase):
    def test_complete_comparison_exports_scored_and_unscored_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state, comparison, output = root / "state", root / "comparison", root / "export"
            state.mkdir()
            comparison.mkdir()
            for directory in (state, comparison):
                write_json(directory / "passed.json", {"passed": True})
            write_json(state / "cycle-plan.json", {"cycles": 10})
            write_json(state / "results.json", {
                "problems": [],
                "cycles": [{"cycle": i, "train_passed": True, "steps": [{"successful": 0, "rollouts": 2048}]}
                           for i in range(1, 11)],
                "final_test": {"rollouts": 2048, "scores": {
                    "val-core/all/acc/mean@8": 0.10, "val-core/all/acc/best@8/mean": 0.16}},
            })
            write_json(state / "timing-report.json", {})
            (state / "final-harness.py").touch()
            write_json(comparison / "results.json", {
                "plan": {"grading_puzzles": 240, "attempts_per_puzzle": 1},
                "incumbent_solve_rate": 0.20,
                "incumbent_solved_puzzles": 48,
                "conditions": {
                    "base": {"requested": 2, "valid": 2, "evaluated": 2,
                             "mean_gain_of_evaluated": -0.05, "best_gain_of_evaluated": 0.0,
                             "slots": [
                                 {"session": 1, "harness": "h1", "status": "evaluated", "solve_rate": 0.10,
                                  "gain": -0.10, "harness_sha256": "abc", "solved_puzzles": 24, "evaluated_puzzles": 240},
                                 {"session": 1, "harness": "h2", "status": "evaluated", "solve_rate": 0.20,
                                  "gain": 0.0, "harness_sha256": "def"},
                             ]},
                    "trained": {"requested": 2, "valid": 1, "evaluated": 0,
                                "mean_gain_of_evaluated": None, "best_gain_of_evaluated": None,
                                "slots": [
                                    {"session": 1, "harness": "h1", "status": "invalid",
                                     "reason": "no candidate returned"},
                                    {"session": 1, "harness": "h2", "status": "rejected_evaluation",
                                     "reason": "failed to score", "harness_sha256": "xyz"},
                                ]},
                },
            })

            def render(target, *unused):
                for extension in ("png", "pdf"):
                    (target / f"whale-self.{extension}").touch()

            with patch.object(report, "plot", side_effect=render):
                report.export(state, comparison, output, None)
            with (output / "checkpoint-comparison-summary.csv").open() as stream:
                base, trained = csv.DictReader(stream)
            self.assertEqual(base["incumbent_solve_percent"], "20.0")
            self.assertEqual(base["incumbent_solved_puzzles"], "48")
            self.assertEqual(base["mean_evaluated_solve_percent"], "15.0")
            self.assertEqual(base["best_evaluated_solve_percent"], "20.0")
            self.assertEqual(base["mean_evaluated_gain_pp"], "-5.0")
            self.assertEqual(base["best_evaluated_gain_pp"], "0.0")
            self.assertEqual(trained["valid_proposals"], "1")
            self.assertEqual(trained["evaluated_proposals"], "0")
            self.assertEqual(trained["best_evaluated_solve_percent"], "")
            self.assertEqual(trained["mean_evaluated_gain_pp"], "")
            with (output / "checkpoint-comparison-slots.csv").open() as stream:
                slots = list(csv.DictReader(stream))
            self.assertEqual(len(slots), 4)
            self.assertEqual((slots[0]["gain_pp"], slots[0]["harness_sha256"]), ("-10.0", "abc"))
            self.assertEqual((slots[0]["solved_puzzles"], slots[0]["evaluated_puzzles"]), ("24", "240"))
            self.assertEqual(slots[1]["solved_puzzles"], "")  # Older saved outcomes contain only a rate.
            self.assertEqual((slots[2]["solve_percent"], slots[2]["reason"]), ("", "no candidate returned"))
            self.assertEqual(slots[3]["status"], "rejected_evaluation")
            with tarfile.open(output / "whale-self-report.tar.gz") as package:
                for name in ("checkpoint-comparison.json", "checkpoint-comparison-summary.csv",
                             "checkpoint-comparison-slots.csv"):
                    self.assertEqual(package.extractfile(name).read(), (output / name).read_bytes())
            self.assertIn("10/10 cycles", report.snapshot(state, root / "control", comparison))


if __name__ == "__main__":
    unittest.main()
