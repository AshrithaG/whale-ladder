"""Verify paired holdout counts and publication of a complete portable report."""

import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from checkpoint_confirmation_report import export


class ConfirmationReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name) / "run"
        self.run.mkdir()
        self.dest = Path(tmp.name) / "work/holdout-confirmation"
        ids = [f"id{i:03d}" for i in range(256)]
        source = self.run / "holdout.parquet"
        source.write_bytes(b"example holdout")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        self.manifest = {"puzzles": [{"puzzle_id": i, "position_key": "board-" + i} for i in ids],
                         "parquet_sha256": digest}
        plan = {"holdout_sha256": digest, "grading_puzzles": 256, "attempts_per_puzzle": 1, "harnesses": {}}
        self.result = {"plan": plan, "conditions": {}}
        conditions = [("incumbent", "h6", {0, 1, 3}), ("base", "h7", {1, 3, 6}),
                      ("trained", "h9", {1, 4, 5, 6})]
        for label, name, solved in conditions:
            path = self.run / (name + ".py")
            path.write_text("# fixture " + name)
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            plan["harnesses"][label] = {"name": name, "path": str(path), "sha256": checksum}
            self.result["conditions"][label] = {
                "status": "evaluated", "harness_sha256": checksum, "evaluated_puzzles": 256,
                "solved_puzzles": len(solved), "solve_rate": len(solved) / 256,
                "correct_by_puzzle": {ids[i]: i in solved for i in reversed(range(256))}}
        self.write_inputs()
        (self.run / "passed.json").write_text('{"passed":true}')

    def write_inputs(self):
        (self.run / "results.json").write_text(json.dumps(self.result))
        (self.run / "holdout-manifest.json").write_text(json.dumps(self.manifest))

    def test_matches_by_id_and_preserves_reproducibility_files(self):
        export(self.run, self.dest)
        with (self.dest / "holdout-summary.csv").open() as stream:
            original, base, trained = csv.DictReader(stream)
        self.assertEqual((original["solved"], original["net_puzzles_vs_incumbent"]), ("3", "0"))
        self.assertEqual((base["gained_vs_incumbent"], base["lost_vs_incumbent"]), ("1", "1"))
        self.assertEqual((trained["both_solved"], trained["neither_solved"]), ("1", "250"))
        self.assertEqual((trained["gained_vs_incumbent"], trained["lost_vs_incumbent"]), ("3", "2"))
        self.assertEqual(float(trained["gain_pp_vs_incumbent"]), 100 / 256)
        with (self.dest / "holdout-per-puzzle.csv").open() as stream:
            puzzles = list(csv.DictReader(stream))
        self.assertEqual(len(puzzles), 256)
        self.assertEqual(puzzles[0], {"puzzle_id": "id000", "incumbent_correct": "1",
                                     "base_correct": "0", "trained_correct": "0"})
        self.assertEqual((self.dest / "holdout.parquet").read_bytes(), b"example holdout")
        self.assertEqual((self.dest / "harnesses/trained-h9.py").read_text(), "# fixture h9")
        self.assertEqual(json.loads((self.dest / "holdout-results.json").read_text()), self.result)
        export(self.run, self.dest)
        (self.dest / "holdout-summary.csv").write_text("existing edit")
        with self.assertRaisesRegex(ValueError, "different or incomplete"):
            export(self.run, self.dest)
        self.assertEqual((self.dest / "holdout-summary.csv").read_text(), "existing edit")

    def test_unfinished_or_corrupted_run_never_publishes(self):
        marker = self.run / "passed.json"
        marker.unlink()
        with self.assertRaisesRegex(ValueError, "has not finished"):
            export(self.run, self.dest)
        self.assertFalse(self.dest.exists())
        marker.write_text('{"passed":true}')
        (self.run / "h9.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            export(self.run, self.dest)
        self.assertFalse(self.dest.exists())
        del self.result["conditions"]["base"]["correct_by_puzzle"]["id000"]
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "per-puzzle scores"):
            export(self.run, self.dest)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
