import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_proposer_write import check_write


class ProposerWriteTests(unittest.TestCase):
    def test_readback_through_mount_alias_and_mistyped_provider_path(self):
        for kind in ("mount", "physical", "wrong-prefix", "wrong-content", "no-file"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                physical = root / "__modal/volumes/vo-test/runs"
                physical.mkdir(parents=True)
                work = root / "runs"
                work.symlink_to(physical, target_is_directory=True)

                def session(prompt, cwd, **kwargs):
                    args = json.loads(prompt.partition("arguments: ")[2].splitlines()[0])
                    self.assertEqual(args, {"file_path": str(work / "check.txt"), "content": "ladder"})
                    self.assertEqual(cwd, str(work))
                    output = Path(args["file_path"])
                    if kind == "physical":
                        output = output.resolve()
                    if kind == "wrong-prefix":
                        output = root / "opt/modal/volumes/vo-test/runs/check.txt"
                        output.parent.mkdir(parents=True)
                    if kind != "no-file":
                        output.write_text("wrong" if kind == "wrong-content" else args["content"])
                    call = SimpleNamespace(name="Write", is_error=False, input={"file_path": str(output)})
                    return SimpleNamespace(exit_code=0, text="DONE", tool_calls=[call], stderr="", token_usage={})

                summary = check_write(work, session)
                self.assertEqual(summary["wrote_file_correctly"], kind in ("mount", "physical"))
                self.assertEqual(summary["expected_file"], str(work / "check.txt"))
                self.assertEqual(len(summary["write_paths"]), 1)
