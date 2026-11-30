"""Verify the bounded pilot, local report downloads and cross-attempt budgets."""
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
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
    def test_refresh_inherits_the_saved_image_and_preserves_receipt_on_failure(self):
        sdk = Mock()
        spec = importlib.util.spec_from_file_location('self_cpu_image', runner.REPO / 'tools/modal_gpu_image.py')
        refresh = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'modal': sdk}):
            spec.loader.exec_module(refresh)
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp) / 'repo'
            repo.mkdir()
            def git(*args):
                return subprocess.check_output(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.com',
                                                *args], cwd=repo, text=True, stderr=subprocess.STDOUT).strip()
            git('init', '-q')
            git('commit', '--allow-empty', '-qm', 'prepared image')
            base = git('rev-parse', 'HEAD')
            git('commit', '--allow-empty', '-qm', 'runtime fix')
            fixed = git('rev-parse', 'HEAD')
            audit = dict(cpu_installation_passed=True, installed_packages={'torch': 'test'},
                         dataset_sha256={'test': 'abc'}, data_fingerprint='data', model='solver',
                         model_revision='pinned', model_weight_bytes=100, whale_revision='whale', constraint_sha256='pin')
            parent = dict(audit, revision=base, source_revision=base, modal_image_id='im-existing', base_image='cuda',
                          model_volume='whale-ladder-candidate-models', model_volume_id='vo-model')
            receipt = Path(temp) / 'cpu.json'
            receipt.write_text(json.dumps(parent))
            sdk.Volume.from_name.side_effect = lambda name, **kw: Mock(object_id='vo-model' if name == parent['model_volume'] else 'vo-results')
            image = sdk.Image.from_id.return_value.add_local_file.return_value.run_commands.return_value.run_function.return_value
            image.object_id = 'im-fixed'
            remote = sdk.App.return_value.function.return_value.return_value.remote
            # Plain mocks need an actual context manager for the app/output.
            from contextlib import nullcontext
            sdk.enable_output.side_effect = nullcontext
            sdk.App.return_value.run.side_effect = nullcontext
            with patch.object(refresh, '__file__', str(repo/'tools/modal_gpu_image.py')):
                remote.return_value = dict(audit, revision=fixed, model_weight_bytes=99)
                with self.assertRaisesRegex(ValueError, 'Refreshed CPU audit'):
                    refresh.prepare(receipt, results_volume='results')
                self.assertEqual(json.loads(receipt.read_text()), parent)
                remote.return_value = dict(audit, revision=fixed)
                refresh.prepare(receipt, results_volume='results')
                self.assertEqual(json.loads(receipt.with_name('cpu-im-existing.json').read_text()), parent)
                record = json.loads(receipt.read_text())
                self.assertEqual((record['source_revision'], record['parent_image_id'], record['modal_image_id'],
                                  record['write_probe_volume_id']), (fixed, 'im-existing', 'im-fixed', 'vo-results'))
                refresh.prepare(receipt, results_volume='results')
                self.assertEqual(remote.call_count, 2)
                (repo/'setup').mkdir()
                (repo/'setup/install.sh').touch()
                git('add', 'setup')
                git('commit', '-qm', 'changed installation')
                with self.assertRaisesRegex(ValueError, 'installation inputs changed'):
                    refresh.prepare(receipt, results_volume='results')
            self.assertTrue(all(c.args == ('im-existing',) for c in sdk.Image.from_id.call_args_list))
            sdk.Image.from_registry.assert_not_called()
            self.assertNotIn('gpu', sdk.App.return_value.function.call_args.kwargs)

    @unittest.skipUnless(shutil.which('node'), 'Node required for the CPU mount probe')
    def test_refresh_write_probe_reads_mounted_weights_and_cleans_up_the_volume(self):
        with patch.dict(sys.modules, {'modal': Mock()}):
            import modal_gpu_image
            with tempfile.TemporaryDirectory() as temp, patch.object(sys, 'path', list(sys.path)):
                root = Path(temp)
                (root/'__modal/volumes/vo-test').mkdir(parents=True)
                (root/'runs').symlink_to(root/'__modal/volumes/vo-test', target_is_directory=True)
                (root/'venv/bin').mkdir(parents=True)
                (root/'venv/bin/node').symlink_to(shutil.which('node'))
                snapshot = root/'hf/hub/models--demo/snapshots/pin'
                snapshot.mkdir(parents=True)
                (snapshot/'model.safetensors').write_bytes(b'weights')
                audit = {'model': 'demo', 'model_revision': 'pin', 'model_weight_bytes': 7}
                (root/'cpu-ready.json').write_text(json.dumps(audit))
                self.assertEqual(modal_gpu_image.verify_self_mount(root, runner.REPO, root/'hf'), audit)
                self.assertFalse(list((root/'runs').iterdir()))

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

    def test_replaced_results_volume_stops_before_gpu_after_cpu_write_probe(self):
        sdk = Mock()
        sdk.Volume.from_name.side_effect = [Mock(object_id='vo-models'), Mock(object_id='vo-replaced')]
        plan = dict(attempt=1, models_volume='models', results_volume='results',
                    model_volume_id='vo-models', results_volume_id='vo-probed')
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {'modal': sdk}):
            with self.assertRaisesRegex(ValueError, 'Results Volume differs'):
                modal_gpu.launch(plan, {}, Path(temp) / 'attempt.json')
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

    def test_image_change_only_after_failed_pretraining_write_check(self):
        prior = dict(self_mode='pilot', trial='test', arm='whale_self', profile=runner.PROFILE,
                     schedule={'cycles': 10}, model_volume_id='vo-models', attempt=0, runtime_revision='old')
        plan = dict(prior, attempt=1, runtime_revision='fixed')
        volume = MemoryVolume({'/modal-control/status.json': {'state': 'failed', 'phase': 'proposer-check'}})
        entries = {'modal-control', 'harness-runs', 'preflight'}
        modal_gpu.check_previous_attempt(volume, entries, prior, plan)
        for invalid in ({'attempt': 0}, {'self_mode': 'resume'}, {'schedule': {'cycles': 1}},
                        {'model_volume_id': 'vo-other'}):
            with self.assertRaises(ValueError):
                modal_gpu.check_previous_attempt(volume, entries, prior, dict(plan, **invalid))
        for existing in ('cycles', 'self-proposer-verified.json', 'self-pilot-passed.json'):
            with self.assertRaises(ValueError):
                modal_gpu.check_previous_attempt(volume, entries | {existing}, prior, plan)
        for status in ({}, {'state': 'running', 'phase': 'proposer-check'}, {'state': 'failed', 'phase': 'cycles'}):
            with self.assertRaises(ValueError):
                modal_gpu.check_previous_attempt(MemoryVolume({'/modal-control/status.json': status}),
                                                 entries, prior, plan)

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
