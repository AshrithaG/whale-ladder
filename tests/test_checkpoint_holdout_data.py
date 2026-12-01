"""Check the predeclared sample, split exclusion, and recoverable holdout publication."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import checkpoint_holdout_data as data


def converted(puzzle_id, board, plies=2):
    return {"extra_info": {"puzzle_id": puzzle_id, "position_key": f"{board} w",
                           "start_fen": f"{board} w - - 0 1", "solution_moves": ["e2e4"] * plies}}


class SelectionTests(unittest.TestCase):
    def test_pool_filters_known_or_duplicate_ids_and_positions_before_ranking(self):
        raws = [
            {"id": "old"}, {"value": None}, {"value": converted("id1", "old_board")},
            {"value": converted("id2", "long", 10)}, {"value": converted("id3", "short", 0)},
            {"value": converted("a", "first")}, {"value": converted("a", "second")},
            {"value": converted("b", "first")}, {"value": converted("c", "third")},
            {"value": converted("d", "fourth")}, {"value": converted("e", "fifth")},
        ]
        candidates = ["first", "third", "fourth"]
        expected = sorted(candidates, key=lambda board: hashlib.sha256(
            f"{data.SALT}\n{board} w".encode()).hexdigest())[:2]
        rows, scanned = data.select_rows(raws, lambda raw: raw["value"], {"old"}, {"old_board w"}, 3, 2)
        self.assertEqual(scanned, 10)
        self.assertEqual([row["extra_info"]["position_key"] for row in rows], [f"{k} w" for k in expected])
        self.assertTrue(all(row["extra_info"]["split"] == "checkpoint_holdout" for row in rows))

    def test_incomplete_pool_is_not_used(self):
        with self.assertRaisesRegex(ValueError, "eligible distinct puzzles"):
            data.select_rows([{}], lambda _: None, set(), set(), 2, 1)

    def test_rejects_inconsistent_position_identity(self):
        row = converted("id", "board")["extra_info"]
        row["start_fen"] = "different w - - 0 1"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            data.identities([row])


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "requires the runtime Parquet library")
class ParquetTests(unittest.TestCase):
    def test_publication_recovery_offline_reuse_and_corruption_detection(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as td:
            domain = Path(td) / "domain"
            old = domain / "data/chess_puzzle"
            old.mkdir(parents=True)
            hashes = []
            for name in data.FILES:
                pq.write_table(pa.Table.from_pylist([converted(name, name)]), old / name)
                hashes.append(f"{data.sha256(old / name)}  {name}")
            fingerprint = hashlib.sha256("\n".join(hashes).encode()).hexdigest()[:16]
            (domain / "scripts").mkdir()
            (domain / "scripts/prepare_chess_puzzle_data.py").write_text(
                "import json\nfrom pathlib import Path\n"
                "def _iter_hf_parquet_rows(source):\n"
                f"    assert source == {data.SOURCE!r}\n"
                "    yield from json.loads(Path(__file__).with_name('rows.json').read_text())\n"
                "def convert_lichess_row(raw):\n    return raw\n")
            raw = domain / "scripts/rows.json"
            raw.write_text(json.dumps([converted(str(n), f"board{n}") for n in range(4)]))
            out = Path(td) / "test"
            with patch.object(data, "CONVERTER_SHA256", data.sha256(domain / "scripts/prepare_chess_puzzle_data.py")), \
                    patch.object(data, "ORIGINAL_FINGERPRINT", fingerprint), patch.object(data, "POOL_SIZE", 4), \
                    patch.object(data, "SAMPLE_SIZE", 2):
                with patch.object(data, "write_json", side_effect=OSError("interrupted")):
                    with self.assertRaisesRegex(OSError, "interrupted"):
                        data.prepare_holdout(domain, out)
                self.assertTrue((out / "holdout.parquet").is_file())
                self.assertFalse((out / "holdout-manifest.json").exists())
                parquet = data.prepare_holdout(domain, out)
                receipt = json.loads((out / "holdout-manifest.json").read_text())
                self.assertEqual(receipt["parquet_sha256"], data.sha256(parquet))
                self.assertEqual(len(receipt["puzzles"]), 2)
                raw.unlink()
                self.assertEqual(data.prepare_holdout(domain, out), parquet)
                with parquet.open("ab") as f:
                    f.write(b"changed")
                with self.assertRaisesRegex(ValueError, "Saved holdout"):
                    data.prepare_holdout(domain, out)


if __name__ == "__main__":
    unittest.main()
