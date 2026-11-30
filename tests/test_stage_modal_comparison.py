"""Exercise the login-node transfer without a Modal client, a network or GPUs."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import stage_modal_comparison as stage


def encoded(value):
    return json.dumps(value).encode()


class Volume:
    object_id = "fixture"

    def __init__(self):
        prefix = str(stage.REMOTE)
        first = f"{prefix}/{stage.FIRST}"
        last = f"{prefix}/{stage.LAST}"
        hf = f"{prefix}/{stage.MODEL}"
        self.feedback = f"harness-runs/mh-persistent-j123-{stage.RUN}-c1-aabbcc"
        data = b"source of harness"
        checksum = hashlib.sha256(data).hexdigest()[:12]
        plan = dict(arm="whale_self", seed=42, cycles=10, steps_per_cycle=1, proposals=3,
                    data_fingerprint="91c2fe70efad772c", solver="Qwen/Qwen3.5-4B",
                    solver_revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
        result = dict(problems=[], cycles=[{"search": {"accepted": "h1", "accepted_harness": checksum}}] * 10,
                      final_test={"rollouts": 2048, "harness": checksum})
        header = encoded({"tensor": {"dtype": "I8", "shape": [1], "data_offsets": [0, 1]}})
        self.files = {
            f"{prefix}/passed.json": encoded(dict(passed=True, cycles=10, invocation="bada55")),
            f"{prefix}/cycle-plan.json": encoded(plan), f"{prefix}/results.json": encoded(result),
            f"{prefix}/timing-report.json": b"{}", f"{prefix}/final-harness.py": data,
            f"{prefix}/provenance-bada55.json": encoded(dict(execution_mode="real", invocation="bada55")),
            f"{first}/passed.json": b'{"passed":true}',
            f"{last}/passed.json": encoded(dict(passed=True, solver_weight_digest="0" * 64,
                                                proposer_weight_digest="0" * 64)),
            f"{first}/harness-run-dir": f"/__modal/volumes/id/{self.feedback}".encode(),
            f"{hf}/.merge_complete": b"", f"{hf}/config.json": b"{}", f"{hf}/tokenizer_config.json": b"{}",
            f"{hf}/tokenizer.json": b"{}", f"{hf}/model.safetensors": len(header).to_bytes(8, "little") + header + b"x",
            f"{self.feedback}/logs/accepted_harness.txt": b"h1", f"{self.feedback}/harnesses/h1/harness.py": data,
            f"{self.feedback}/logs/evolution_summary.jsonl": b"{}\n",
            f"{self.feedback}/logs/frontier_val.json": b"{}",
            f"{self.feedback}/logs/mh_val/h1/qwen3.5-4b/val.json": b"{}",
            f"{prefix}/c8-train/large_checkpoint.pt": b"ignored",
        }
        self.downloaded = []
        self.fail_at = None

    def iterdir(self, path, *, recursive):
        assert path == "/" and recursive
        for name, data in self.files.items():
            yield SimpleNamespace(path=name, type=SimpleNamespace(name="FILE"), size=len(data), mtime=1)
        yield SimpleNamespace(path=f"{self.feedback}/harnesses/h2", type=SimpleNamespace(name="DIRECTORY"))

    def read_file(self, path):
        return iter([self.files[path.lstrip("/")]])

    def read_file_into_fileobj(self, path, stream, progress_cb):
        key = path.lstrip("/")
        self.downloaded.append(key)
        if key == self.fail_at:
            stream.write(self.files[key][:4])
            raise ConnectionError("test interruption")
        count = stream.write(self.files[key])
        progress_cb(advance=count)
        return count


class StageTests(unittest.TestCase):
    def test_resume_preserves_completed_files_and_remaps_feedback_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / stage.RUN
            remote = Volume()
            final = f"{stage.REMOTE}/{stage.MODEL}/model.safetensors"
            remote.fail_at = final
            with self.assertRaises(ConnectionError):
                stage.stage(remote, dest)
            self.assertFalse(dest.exists())
            earlier = remote.downloaded[0]
            remote.fail_at = None
            stage.stage(remote, dest)
            self.assertEqual(remote.downloaded.count(earlier), 1)
            self.assertEqual(remote.downloaded.count(final), 2)
            self.assertFalse(any("c8-train" in p for p in remote.downloaded))
            self.assertEqual(Path((dest / stage.FIRST / "harness-run-dir").read_text().strip()),
                             dest / stage.FIRST / "context")
            self.assertTrue((dest / stage.FIRST / "context/harnesses/h2").is_dir())
            stage.check_inputs(dest)
            with self.assertRaisesRegex(ValueError, "will not be replaced"):
                stage.stage(remote, dest)

    def test_truncated_model_never_publishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / stage.RUN
            remote = Volume()
            file = f"{stage.REMOTE}/{stage.MODEL}/model.safetensors"
            remote.files[file] = remote.files[file][:-1]
            with self.assertRaisesRegex(ValueError, "Incomplete tensor data"):
                stage.stage(remote, dest)
            self.assertFalse(dest.exists())

    def test_modified_remote_inputs_do_not_mix_with_staged_partial_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / stage.RUN
            remote = Volume()
            remote.fail_at = f"{stage.REMOTE}/{stage.MODEL}/model.safetensors"
            with self.assertRaises(ConnectionError):
                stage.stage(remote, dest)
            remote.files[f"{stage.REMOTE}/timing-report.json"] = b"again"
            with self.assertRaisesRegex(ValueError, "different inputs"):
                stage.stage(remote, dest)
            self.assertFalse(dest.exists())

    def test_wrong_feedback_directory_refused(self):
        remote = Volume()
        remote.files[f"{stage.REMOTE}/{stage.FIRST}/harness-run-dir"] = b"/some/other/run"
        with self.assertRaisesRegex(ValueError, "Unexpected cycle 1"):
            stage.plan_download(remote)


if __name__ == "__main__":
    unittest.main()
