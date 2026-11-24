"""Exercise the cold-start and checksum paths without allocating GPUs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from two_gpu_search import Experiment
from persistent_search import PersistentSearch


class ColdStartupTests(unittest.TestCase):
    def experiment(self):
        obj = object.__new__(Experiment)
        obj.processes = {'solver0': SimpleNamespace(poll=lambda: None)}
        return obj

    def test_observed_cold_warmup_can_finish_after_old_timeout(self):
        obj = self.experiment()
        clock = [0.0]
        def request(*args, **kwargs):
            if clock[0] < 1310:
                raise OSError('engine is still warming up')
            return {'data': [{'id': 'solver'}]}
        obj.request = Mock(side_effect=request)
        with patch('two_gpu_search.time.monotonic', side_effect=lambda: clock[0]), \
             patch('two_gpu_search.time.sleep', side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
            obj.wait_ready('solver0')
        self.assertGreaterEqual(clock[0], 1310)
        self.assertLess(clock[0], 2700)

    def test_unready_server_still_has_a_finite_startup_limit(self):
        obj = self.experiment()
        obj.request = Mock(side_effect=OSError('not ready'))
        clock = [0.0]
        with patch('two_gpu_search.time.monotonic', side_effect=lambda: clock[0]), \
             patch('two_gpu_search.time.sleep', side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
            with self.assertRaisesRegex(TimeoutError, '2700s'):
                obj.wait_ready('solver0')
        self.assertEqual(clock[0], 2700)

    def test_explicit_short_limit_and_server_exit_still_fail(self):
        obj = self.experiment()
        obj.request = Mock(side_effect=OSError('not ready'))
        with patch('two_gpu_search.time.monotonic', side_effect=[0, 0, 5]), \
             patch('two_gpu_search.time.sleep'):
            with self.assertRaisesRegex(TimeoutError, '4s'):
                obj.wait_ready('solver0', timeout=4)
        obj.processes['solver0'].poll = lambda: 1
        with self.assertRaisesRegex(RuntimeError, 'exited'):
            obj.wait_ready('solver0')


class ChecksumTests(unittest.TestCase):
    def test_long_checksum_keeps_all_parameters_and_publishes_real_digest(self):
        checksums = {'layer.weight': 'abc', 'layer.bias': 'def'}
        with tempfile.TemporaryDirectory() as tmp:
            obj = object.__new__(PersistentSearch)
            obj.out = Path(tmp)
            obj.processes = {'proposer': SimpleNamespace(pid=123)}
            obj.event = Mock()
            obj.request = Mock(return_value={'results': [checksums]})
            digest = obj.weight_digest('proposer')
            args, kwargs = obj.request.call_args
            self.assertEqual(args[:2], ('proposer', '/collective_rpc'))
            self.assertEqual(json.loads(args[2]), {'method': 'compute_weight_checksums', 'timeout': 1200})
            self.assertEqual(kwargs['timeout'], 1230)
            self.assertEqual(digest, hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest())
            record = json.loads((obj.out / 'weight-checksums.jsonl').read_text())
            self.assertEqual(record['checksums'], checksums)
            self.assertEqual(record['digest'], digest)
            obj.request.return_value = {'results': [{}]}
            with self.assertRaisesRegex(RuntimeError, 'full weight checksums'):
                obj.weight_digest('proposer')


class ConfigurationTests(unittest.TestCase):
    def test_both_real_launcher_branches_receive_the_longer_watchdog(self):
        script = (ROOT / 'setup/preflight.sh').read_text()
        function = script[script.index('training_config() ('):script.index('check "actual training launcher configuration"')]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'ladder').mkdir()
            (root / 'ladder/arm_env.sh').write_text(':\n')
            for hybrid in ('2', ''):
                with self.subTest(hybrid=hybrid):
                    env = dict(os.environ, LADDER_HOME=str(root), LADDER_ROOT=str(root),
                               RUN_NAME='test', TRAIN_SCRIPT='/unused/trainer.sh', HYBRID_NUM_GPUS=hybrid,
                               ARM='whale_qwen27b', PROFILE='h100')
                    # Replace only the watchdog executable; execute the real shell function.
                    prefix = 'timeout() { printf "%s\\n" "$1" >> "$LADDER_ROOT/watchdog"; return 0; }\n'
                    completed = subprocess.run(['bash', '-c', prefix + function + '\ntraining_config'],
                                               env=env, capture_output=True, text=True)
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    self.assertEqual((root / 'watchdog').read_text().splitlines()[-1], '900')


if __name__ == '__main__':
    unittest.main()
