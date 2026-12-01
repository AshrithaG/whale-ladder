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
from run_state import phase_passed, read_json, write_json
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

    def test_comparison_checks_the_transferred_cycle_one_incumbent(self):
        state = self.root / "run"
        state.mkdir()
        write_json(state / "passed.json", {"passed": True})
        write_json(state / "cycle-plan.json", {"cycles": 10, "steps_per_cycle": 1, "proposals": 3,
                                              "solver": "base-4b", "solver_revision": "revision"})
        hf = state / "c10-train/checkpoints/run/global_step_10/hf"
        hf.mkdir(parents=True)
        for name in (".merge_complete", "config.json", "tokenizer_config.json", "model.safetensors"):
            (hf / name).write_bytes(b"model")
        first = state / "whale_self-c1-search"
        last = state / "whale_self-c10-search"
        first.mkdir()
        last.mkdir()
        write_json(first / "passed.json", {"passed": True})
        write_json(last / "passed.json", {"passed": True, "solver_weight_digest": "weights"})
        context = first / "context"
        (context / "logs").mkdir(parents=True)
        (context / "logs/accepted_harness.txt").write_text("h6\n")
        (first / "harness-run-dir").write_text(str(context) + "\n")
        accepted = context / "harnesses/h6/harness.py"
        accepted.parent.mkdir(parents=True)
        accepted.write_text("# selected\n")
        digest = comparison.sha(accepted)
        write_json(state / "results.json", {"cycles": [{"search": {"accepted": "h6", "accepted_harness": digest[:12]}}]})
        test = self.root / "data/chess_puzzle/lichess_puzzles_test_256.parquet"
        test.parent.mkdir(parents=True)
        test.write_bytes(b"test")
        with patch.dict(os.environ, {"WEAK_PROPOSER_MODEL": "base-4b", "WEAK_PROPOSER_REVISION": "revision"}):
            self.assertEqual(comparison.comparison_inputs(state, self.root)["incumbent_sha256"], digest)
            accepted.write_text("# wrong context\n")
            with self.assertRaisesRegex(ValueError, "cycle-1 winning harness"):
                comparison.comparison_inputs(state, self.root)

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
            correct = 48 if name == "h0" else 60
            write_json(path / "val.json", {"success_rate": correct / 240, "solved_examples": correct,
                                           "num_examples": 240})
            return [{"status": "evaluated"}]

        engine.score.side_effect = score
        with patch.dict(os.environ, {"LADDER_PHASE_DEADLINE_UNIX": ""}):
            result = comparison.grade(self.root, plan, engine, None)
            self.assertEqual(engine.score.call_count, 3)
            engine.score.reset_mock()
            # Existing receipts recorded only the success rate.
            marker = self.root / "scores/incumbent/outcome.json"
            old = read_json(marker)
            del old["solved_puzzles"], old["evaluated_puzzles"]
            write_json(marker, old)
            self.assertEqual(comparison.grade(self.root, plan, engine, None), result)
            engine.score.assert_not_called()
        self.assertEqual(result["incumbent_solved_puzzles"], 48)
        for entry in result["conditions"].values():
            self.assertEqual((entry["requested"], entry["valid"], entry["evaluated"]), (6, 1, 1))
            self.assertAlmostEqual(entry["mean_gain_of_evaluated"], 0.05)
            self.assertEqual((entry["slots"][0]["solved_puzzles"], entry["slots"][0]["evaluated_puzzles"]),
                             (60, 240))

    def test_failed_proposer_client_does_not_count_as_model_result(self):
        fmt = self.root / "base/format_check"
        fmt.mkdir(parents=True)
        plan = {"sessions_per_condition": 1, "slots_per_session": 1}
        row = {"session": 1, "slots": ["h7"], "valid": [], "invalid": [],
               "exit_code": 1, "tokens": {"output_tokens": 0}, "tool_calls": 0}
        write_json(fmt / "format_check.json", {"sessions": [row]})
        with self.assertRaisesRegex(RuntimeError, "base session 1 failed"):
            list(comparison.slots(self.root, "base", plan))
        row["tokens"]["output_tokens"] = 33
        write_json(fmt / "format_check.json", {"sessions": [row]})
        (_, _, _, reason), = comparison.slots(self.root, "base", plan)
        self.assertEqual(reason, "no candidate returned")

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
