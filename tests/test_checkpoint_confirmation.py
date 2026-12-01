"""Verify locked-input scoring, trace pairing and partial-run recovery without launching GPUs."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import checkpoint_confirmation as confirm
from cycle_controller import sha
from run_state import read_json, write_json


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.root = Path(temp.name).resolve()
        self.domain = self.root / "chess"
        self.pilot = self.root / "pilot"
        self.out = self.root / "confirm"
        self.state = self.root / "cycles/whale"
        self.data = self.out / "holdout.parquet"
        self.out.mkdir()
        self.data.write_bytes(b"fixed mock holdout")
        self.ids = ["C", "A", "B"]  # Runtime _read_examples order, distinct from physical parquet row order.
        write_json(self.out / "holdout-manifest.json", {
            "parquet_sha256": sha(self.data), "puzzles": [{"puzzle_id": i} for i in ["A", "B", "C"]],
        })
        raw = self.domain / "meta_harness/config-chess-puzzle.json"
        raw.parent.mkdir(parents=True)
        config = {"task_profiles": {"mh_val": {"dataset_path": "original", "limit": 256}},
                  "seeds": [42], "models": [{"model": "q", "temperature": 1.0}], "eval": {"limit": 256}}
        write_json(raw, config)
        self.locked = {}
        conditions = {}
        for label, (name, n, _) in confirm.LOCKED.items():
            if label == "incumbent":
                path = self.state / "harnesses" / name / "harness.py"
            else:
                path = self.pilot / label / "format_check/session2/harnesses" / name / "harness.py"
            path.parent.mkdir(parents=True)
            path.write_text(label)
            self.locked[label] = (name, n, sha(path))
            if label == "incumbent":
                self.plan = {"incumbent": str(path), "incumbent_sha256": sha(path),
                             "fixed_solver_weight_digest": confirm.SOLVER_DIGEST,
                             "fixed_solver_and_trained_proposer": str(self.root / "checkpoint"),
                             "grading_puzzles": 240, "attempts_per_puzzle": 1}
            else:
                conditions[label] = {"slots": [{"session": 2, "harness": name, "status": "evaluated",
                                               "harness_sha256": sha(path), "solved_puzzles": n,
                                               "evaluated_puzzles": 240}]}
        write_json(self.pilot / "results.json", {"plan": self.plan, "incumbent_solved_puzzles": 20,
                                               "conditions": conditions})
        write_json(self.pilot / "passed.json", {"passed": True})
        env = {"DOMAIN_DIR": str(self.domain), "LADDER_HOME": str(ROOT), "SOLVER_PORT": "12345",
               "SOLVER_SERVED_NAME": "q", "LADDER_PHASE_DEADLINE_UNIX": ""}
        self.enter(patch.dict(os.environ, env))
        self.enter(patch.object(confirm, "LOCKED", self.locked))
        self.enter(patch.object(confirm, "PUZZLES", 3))
        self.enter(patch.object(confirm, "comparison_inputs", return_value=self.plan))
        self.enter(patch.object(confirm, "prepare_holdout", return_value=self.data))
        confirm.write_grading_config(ROOT, self.domain, self.pilot, "checkpoint", self.pilot / "grader/grade.parquet", 240)
        runner = ModuleType("autoharness_chess_puzzle.runner")
        runner._read_examples = MagicMock(return_value=[SimpleNamespace(example_id=i) for i in self.ids])
        meta = ModuleType("meta_harness.meta_harness_chess_puzzle")
        meta.run_sweep = MagicMock()
        self.enter(patch.dict(sys.modules, {runner.__name__: runner, meta.__name__: meta}))
        self.engine = self.enter(patch.object(confirm, "PersistentSearch")).return_value
        self.engine.digest = confirm.SOLVER_DIGEST
        self.engine.score.side_effect = self.score

    def enter(self, context):
        obj = context.start()
        self.addCleanup(context.stop)
        return obj

    def score(self, sweep, config, harnesses, logs):
        (name, _), = harnesses
        directory = logs / "mh_val" / name / "solver"
        directory.mkdir(parents=True)
        flags = [name == "h9", True, False]
        write_json(directory / "val.json", {"metadata": {"dataset_path": str(self.data), "seed": 42, "limit": 3},
                                         "num_examples": 3, "success_rate": sum(flags) / 3, "solved_examples": sum(flags)})
        (directory / "trajectories.jsonl").write_text("".join(
            json.dumps({"example_id": "redacted", "correct": f}) + "\n" for f in flags))
        return [{"status": "evaluated"}]

    def test_interrupted_score_resumes_and_pairs_by_seeded_evaluator_order(self):
        def fail_second(sweep, config, harnesses, logs):
            if harnesses[0][0] == "h7":
                raise RuntimeError("interrupted")
            return self.score(sweep, config, harnesses, logs)

        self.engine.score.side_effect = fail_second
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            confirm.run(self.state, self.pilot, self.out)
        self.assertFalse((self.out / "passed.json").exists())
        self.engine.score.reset_mock()
        self.engine.score.side_effect = self.score
        with patch.dict(os.environ, {"SOLVER_PORT": "12400"}):
            confirm.run(self.state, self.pilot, self.out)
        self.assertEqual([c.args[2][0][0] for c in self.engine.score.call_args_list], ["h7", "h9"])
        result = read_json(self.out / "results.json")
        self.assertEqual(result["conditions"]["trained"]["correct_by_puzzle"], {"C": True, "A": True, "B": False})
        self.assertEqual(result["conditions"]["incumbent"]["correct_by_puzzle"], {"C": False, "A": True, "B": False})
        self.assertEqual(result["plan"]["holdout_sha256"], sha(self.data))
        self.engine.initialize.reset_mock()
        confirm.run(self.state, self.pilot, self.out)
        self.engine.initialize.assert_not_called()

    def test_edited_locked_candidate_refused_before_scoring(self):
        candidate = self.pilot / "trained/format_check/session2/harnesses/h9/harness.py"
        candidate.write_text("edited after pilot")
        with self.assertRaisesRegex(ValueError, "Locked trained harness changed"):
            confirm.run(self.state, self.pilot, self.out)
        self.engine.initialize.assert_not_called()

    def test_mismatched_pilot_settings_refused(self):
        config = self.pilot / "grader/config.json"
        value = read_json(config)
        value["models"][0]["temperature"] = 0.0
        write_json(config, value)
        with self.assertRaisesRegex(ValueError, "settings differ"):
            confirm.run(self.state, self.pilot, self.out)
        self.engine.initialize.assert_not_called()

    def test_incomplete_paired_log_is_preserved_and_recovers_on_resume(self):
        def truncate_base(sweep, config, harnesses, logs):
            rows = self.score(sweep, config, harnesses, logs)
            if harnesses[0][0] == "h7":
                trace, = logs.rglob("trajectories.jsonl")
                trace.write_text(trace.read_text().splitlines()[0] + "\n")
            return rows

        self.engine.score.side_effect = truncate_base
        with self.assertRaises(ValueError):
            confirm.run(self.state, self.pilot, self.out)
        self.assertEqual(len(list((self.out / "scores").glob("base.unfinished-*"))), 1)
        self.engine.score.side_effect = self.score
        self.engine.score.reset_mock()
        confirm.run(self.state, self.pilot, self.out)
        self.assertEqual([c.args[2][0][0] for c in self.engine.score.call_args_list], ["h7", "h9"])

    def test_reject_inconsistent_trajectory_ids_or_totals(self):
        logs = self.out / "logs"
        self.score(None, None, [("h6", None)], logs)
        trace = logs / "mh_val/h6/solver/trajectories.jsonl"
        outcome = {"evaluated_puzzles": 3, "solved_puzzles": 2, "solve_rate": 2/3, "status": "evaluated"}
        with self.assertRaisesRegex(ValueError, "totals disagree"):
            confirm.paired_outcomes(self.out, "h6", outcome, self.data, self.ids)
        trace.write_text(trace.read_text().replace('"redacted"', '"A"', 1))
        with self.assertRaisesRegex(ValueError, "Unexpected trajectory identity"):
            confirm.paired_outcomes(self.out, "h6", outcome, self.data, self.ids)


if __name__ == "__main__":
    unittest.main()
