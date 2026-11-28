"""Recover interrupted experiment records and export comparable metrics on CPU."""

import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import checkpoint_comparison as comparison
from run_state import phase_passed, write_json
import stampede3_report as report


class Stampede3Tests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_torn_pass_receipt_is_not_reused(self):
        path = self.root / "passed.json"
        path.write_text('{"passed": tr')
        self.assertFalse(phase_passed(self.root))
        write_json(path, {"passed": True})
        self.assertTrue(phase_passed(self.root))

    def test_comparison_skips_saved_score_and_counts_empty_slots(self):
        incumbent = self.root / "incumbent.py"
        incumbent.write_text("# unchanged baseline\n")
        plan = {"incumbent": str(incumbent), "slots_per_session": 3, "sessions_per_condition": 2}
        for label in comparison.CONDITIONS:
            output = self.root / label / "format_check"
            candidate = output / "session1/harnesses/h1/harness.py"
            candidate.parent.mkdir(parents=True)
            candidate.write_text(f"# {label}\n")
            write_json(output / "format_check.json", {"sessions": [
                {"session": 1, "slots": ["h1", "h2", "h3"], "valid": ["h1"], "invalid": []},
                {"session": 2, "slots": ["h1", "h2", "h3"], "valid": [], "invalid": []},
            ]})

        engine = MagicMock()

        def score(sweep, config, harnesses, logs):
            (name, _), = harnesses
            path = logs / "mh_val" / name / "solver"
            path.mkdir(parents=True)
            write_json(path / "val.json", {"success_rate": 0.2 if name == "h0" else 0.25})
            return [{"status": "evaluated"}]

        engine.score.side_effect = score
        with patch.dict(os.environ, {"LADDER_PHASE_DEADLINE_UNIX": ""}):
            result = comparison.grade(self.root, plan, engine, None)
            self.assertEqual(engine.score.call_count, 3)
            engine.score.reset_mock()
            self.assertEqual(comparison.grade(self.root, plan, engine, None), result)
            engine.score.assert_not_called()
        for entry in result["conditions"].values():
            self.assertEqual((entry["requested"], entry["valid"], entry["evaluated"]), (6, 1, 1))
            self.assertAlmostEqual(entry["mean_gain_of_evaluated"], 0.05)

    def test_report_keeps_training_and_final_test_metrics_separate(self):
        state = self.root / "whale_self-test-s42"
        state.mkdir()
        result = {"problems": [], "cycles": [
            {"cycle": 1, "train_passed": True, "steps": [{"successful": 100, "rollouts": 2048}]},
        ], "final_test": {"rollouts": 2048, "scores": {
            "val-core/all/acc/mean@8": 0.20, "val-core/all/acc/best@8/mean": 0.30,
        }}}
        write_json(state / "results.json", result)
        for name in ("cycle-plan.json", "timing-report.json", "provenance-job.json"):
            write_json(state / name, {})
        write_json(state / "passed.json", {"passed": True})
        (state / "final-harness.py").touch()
        destination = self.root / "report"

        def mock_render(directory, rows, mean, best):
            self.assertEqual(rows, [(1, 100, 2048, 100 / 2048)])
            self.assertEqual((mean, best), (0.20, 0.30))
            for ext in ("png", "pdf"):
                (directory / f"whale-self.{ext}").touch()

        with patch.object(report, "plot", side_effect=mock_render):
            report.export(state, self.root / "comparison", destination, None)
        self.assertIn("final,,,,0.2,0.3", (destination / "metrics.csv").read_text())
        with tarfile.open(destination / "whale-self-report.tar.gz") as bundle:
            self.assertIn("provenance/provenance-job.json", bundle.getnames())
            self.assertIn("whale-self.png", bundle.getnames())


if __name__ == "__main__":
    unittest.main()
