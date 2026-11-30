"""Verify the bounded pilot, local report downloads and cross-attempt budgets."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import modal_self as runner
import modal_gpu
import stampede3_report as report


class MemoryVolume:
    def __init__(self, records):
        self.records = {p: json.dumps(v).encode() for p, v in records.items()}

    def read_file(self, path):
        if path not in self.records:
            raise FileNotFoundError(path)
        return [self.records[path]]

    def listdir(self, path):
        prefix = path.rstrip('/') + '/'
        return [SimpleNamespace(path=prefix + name) for name in
                {p[len(prefix):].split('/')[0] for p in self.records if p.startswith(prefix)}]


class SelfRunTests(unittest.TestCase):
    def test_cpu_receipt_checks_actual_mounted_weights_after_image_build(self):
        spec = importlib.util.spec_from_file_location('cpu_prepare_test', runner.REPO / 'tools/modal_candidate.py')
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'modal': Mock()}):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            expected = {'model': 'Qwen/test', 'model_revision': 'abc', 'model_weight_bytes': 5}
            (root / 'cpu-ready.json').write_text(json.dumps(expected))
            snapshot = root / 'hub/models--Qwen--test/snapshots/abc'
            snapshot.mkdir(parents=True)
            for contents in (None, b'x', b'abcde'):
                if contents:
                    (snapshot / 'model.safetensors').write_bytes(contents)
                if contents == b'abcde':
                    self.assertEqual(module.read_receipt(root, root), expected)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'model cache'):
                        module.read_receipt(root, root)

    def test_workspace_switch_stops_before_creating_app_or_submitting_gpu(self):
        sdk = Mock()
        sdk.Volume.from_name.return_value.object_id = 'vo-other'
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {'modal': sdk}):
            path = Path(temp) / 'attempt.json'
            with self.assertRaisesRegex(ValueError, 'workspace'):
                modal_gpu.launch({'models_volume': 'cached', 'model_volume_id': 'vo-verified'}, {}, path)
            self.assertFalse(path.exists())
            sdk.Volume.from_name.assert_called_once_with('cached')
            sdk.App.assert_not_called()

    def test_previous_pilot_blocks_duplicate_or_premature_gpu_submission(self):
        prior = {'attempt': 0, 'runtime_revision': 'abc'}
        for mode, records in [('resume', {}), ('pilot', {'/self-pilot-passed.json': {'cycle': 1}}),
                              ('compare', {'/self-pilot-passed.json': {'cycle': 1},
                                           runner.STATE + '/cycle-plan.json': {'cycles': 10}})]:
            with self.subTest(mode=mode):
                sdk = Mock()
                sdk.Volume.from_name.side_effect = [Mock(), MemoryVolume({'/modal-control/plan.json': prior, **records})]
                plan = dict(models_volume='models', results_volume='results', attempt=1, self_mode=mode,
                            runtime_revision='abc', profile=runner.PROFILE)
                with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {'modal': sdk}):
                    with self.assertRaises(ValueError):
                        modal_gpu.launch(plan, {}, Path(temp) / 'attempt.json')
                    sdk.App.assert_not_called()

    def test_budget_uses_verified_elapsed_or_reserves_entire_request(self):
        volume = MemoryVolume({'/modal-control/plan.json': {'attempt': 2},
                               '/modal-control/runtime.json': {'elapsed_seconds': 100.1},
                               '/modal-control-attempt0/plan.json': {'attempt': 0},
                               '/modal-control-attempt0/runtime.json': {'elapsed_seconds': 2500}})
        history = [{'plan': {'resources': {'timeout': 7200, 'startup_timeout': 600}, 'attempt': i}} for i in range(3)]
        self.assertEqual(runner.budget_used(volume, history), 2500 + 7200 + 101 + 3*600)

    def test_budget_and_live_app_block_submission(self):
        with tempfile.TemporaryDirectory() as temp:
            local = Path(temp)
            cpu = local / 'cpu.json'
            cpu.write_text('{"source_revision":"abc"}')
            previous = [{'app_id': 'ap-test', 'plan': {'attempt': 0, 'resources': {'timeout': 36_000, 'startup_timeout': 600}}}]
            with patch.object(runner, 'LOCAL', local), patch.object(runner, 'CPU', cpu), \
                 patch.object(runner, 'records', return_value=previous), \
                 patch('subprocess.check_output', return_value='abc'), \
                 patch.object(runner, 'app_state', side_effect=['ephemeral (detached)', 'stopped']), \
                 patch.object(runner, 'child') as submit:
                for msg in ('Previous App', 'exceeds limits'):
                    with self.assertRaisesRegex(ValueError, msg):
                        runner.submit('resume', 2, MemoryVolume({}))
                submit.assert_not_called()

    def test_partial_export_uses_only_passed_weights_without_final_metrics(self):
        volume = MemoryVolume({
            runner.STATE + '/c1-train/passed.json': {'passed': True, 'metrics': {'1': {
                'online_rsft/accepted': 64, 'online_rsft/total': 2048}}},
            runner.STATE + '/c2-train/training-metrics.jsonl': {}})
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'LOCAL', Path(temp)), \
             patch.object(report, 'plot') as plot:
            runner.export(volume)
            output = Path(temp) / 'reports/partial'
            with (output / 'training-only.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r['cycle'] for r in rows], ['1'])
            plot.assert_called_once_with(output, [(1, 64, 2048, 64/2048)], None, None)
            self.assertFalse((output.parent / 'whale-self-report.tar.gz').exists())


if __name__ == '__main__':
    unittest.main()
