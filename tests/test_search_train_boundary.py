"""Search/train ownership and checkpoint identity across close, sleep, and retry."""
import json
import os
import signal
import subprocess
from pathlib import Path
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import cycle_controller as controller
from switch_router import BackendPool
from two_gpu_search import Experiment


class PolicyTests(unittest.TestCase):
    def test_defaults_overrides_and_invalid_config(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(controller.search_train_boundary('whale_qwen27b', True), 'close')
            self.assertEqual(controller.search_train_boundary('whale_qwen4b', True), 'sleep')
            self.assertEqual(controller.search_train_boundary('whale_self', True), 'sleep')
            self.assertEqual(controller.search_train_boundary('rsft_only', False), 'none')
        for value in ('close', 'sleep'):
            with patch.dict(os.environ, LADDER_SEARCH_TRAIN_BOUNDARY=value):
                self.assertEqual(controller.search_train_boundary('whale_qwen27b', True), value)
                with self.assertRaisesRegex(ValueError, 'requires persistent'):
                    controller.search_train_boundary('whale_qwen27b', False)
        with patch.dict(os.environ, LADDER_SEARCH_TRAIN_BOUNDARY='unknown'):
            with self.assertRaisesRegex(ValueError, 'close or sleep'):
                controller.search_train_boundary('whale_qwen27b', True)


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        previous_cwd = Path.cwd()
        self.addCleanup(os.chdir, previous_cwd)
        (self.root / 'domain').mkdir()
        (self.root / 'base.py').write_text('base harness\n')
        self.env = dict(LADDER_HOME=str(ROOT), OUT_ROOT=str(self.root / 'out'),
            DOMAIN_DIR=str(self.root / 'domain'), BASE_HARNESS=str(self.root / 'base.py'),
            CYCLES='2', STEPS_PER_CYCLE='1', SEARCH_ITERS='1', SEED='42',
            SOLVER_MODEL='solver', SOLVER_MODEL_REVISION='solver-pin',
            QWEN27B_MODEL='Qwen/Qwen3.8-27B', QWEN27B_REVISION='27b-pin',
            WEAK_PROPOSER_MODEL='4b', WEAK_PROPOSER_REVISION='4b-pin',
            LADDER_PERSISTENT_SEARCH='1', LADDER_GPU_CHECK='skip', PROPOSER_BACKEND='local')
        self.arm = 'whale_qwen27b'
        self.events, self.engines, self.training = [], [], []
        self.fail_close = self.fail_c2_once = self.fail_eval_once = self.change_proposer = self.stale_solver = False
        owner = self

        class Engine:
            def __init__(engine):
                engine.out = Path(os.environ['SWITCH_OUT'])
                engine.checkpoint = Path(os.environ['SWITCH_CHECKPOINT'])
                engine.parked, engine.closed = False, False
                index = len(owner.engines) + 1
                engine.pids = dict(solver0=index * 10, solver1=index * 10 + 1, proposer=index * 10 + 2)
                engine.server_log_directory = str(engine.out)
                engine.digest = 'solver:' + str(engine.checkpoint)
                engine.proposer_digest = 'frozen'
                if index > 1 and owner.change_proposer:
                    engine.proposer_digest = 'changed'
                if index > 1 and owner.stale_solver:
                    engine.digest = owner.engines[0].digest
                owner.engines.append(engine)

            def initialize(engine):
                owner.events.append(('initialize', engine.checkpoint.name))

            def park(engine, receipt):
                owner.events.append(('park', receipt.name))
                engine.parked = True
                receipt.write_text('{}')

            def refresh(engine, checkpoint):
                owner.events.append(('refresh', checkpoint.parent.name))
                engine.checkpoint = checkpoint.parent
                engine.digest = 'solver:' + str(engine.checkpoint)
                engine.parked = False

            def close(engine):
                owner.events.append(('close-begin', engine.checkpoint.name))
                if owner.fail_close:
                    raise RuntimeError('shutdown failed')
                engine.closed = True
                owner.events.append(('close-end', engine.checkpoint.name))

            def verify_pids(engine):
                pass

            def search(engine, mh, iterations):
                run = engine.out / 'harness-run'
                (run / 'logs').mkdir(parents=True)
                selected = run / 'harnesses/h2/harness.py'
                selected.parent.mkdir(parents=True)
                selected.write_text('accepted ' + engine.checkpoint.name + '\n')
                (run / 'logs/accepted_harness.txt').write_text('h2')
                (engine.out / 'harness-run-dir').write_text(str(run))
                return dict(candidates_evaluated=2, candidates_rejected=1)

        self.Engine = Engine

    @property
    def state(self):
        return self.root / f'out/cycles/{self.arm}-unit-s42'

    def command(self, args, env=None):
        if args[:2] == ['bash', '-c']:
            (Path(args[-1]) / 'hf').mkdir(exist_ok=True)
        elif len(args) > 1 and 'make_mh_config.py' in args[1]:
            Path(args[-1]).write_text('{}')
        elif args[0] == 'bash':
            directory = Path(args[-1])
            directory.mkdir(parents=True, exist_ok=True)
            mode = env['HYBRID_MODE']
            self.events.append((mode, directory.name))
            self.training.append(dict(env))
            if mode == 'eval' and self.fail_eval_once:
                self.fail_eval_once = False
                (directory / 'evaluation-evidence').write_text('preserved')
                raise RuntimeError('simulated evaluation interruption')
            if mode == 'train':
                if directory.name == 'c2-train' and self.env.get('LADDER_SEARCH_TRAIN_BOUNDARY',
                        'close' if self.arm == 'whale_qwen27b' else 'sleep') == 'close':
                    self.assertTrue(all(engine.closed for engine in self.engines),
                                    'Training began before resident search shutdown completed')
                    self.assertNotIn('HYBRID_PERSISTENT_SLEEP_RECEIPT', env)
                if directory.name == 'c2-train' and self.fail_c2_once:
                    self.fail_c2_once = False
                    (directory / 'oom-evidence').write_text('preserved')
                    raise RuntimeError('simulated OOM')
                resume = env.get('HYBRID_RESUME_CHECKPOINT')
                step = int(resume.rsplit('_', 1)[1]) + 1 if resume else 1
                checkpoint = directory / 'checkpoints' / env['HYBRID_RUN_NAME'] / f'global_step_{step}'
                (checkpoint / 'actor').mkdir(parents=True)
                (checkpoint / 'data.pt').write_text('dataloader')
            (directory / 'passed.json').write_text('{"passed":true}')
        else:
            (self.state / 'results.json').write_text('{"problems":[]}')

    def run_controller(self):
        mh = SimpleNamespace(__name__='fixture', PROMPT_ONLY=False)
        with patch.dict(os.environ, self.env, clear=True), \
             patch.dict(sys.modules, {'meta_harness': SimpleNamespace(meta_harness_chess_puzzle=mh)}), \
             patch.object(controller, 'validate_mode'), patch.object(controller, 'validate_candidate'), \
             patch.object(controller, 'PersistentSearch', self.Engine), \
             patch.object(controller, 'command', side_effect=self.command):
            controller.run(self.arm, 'unit')

    def search_receipt(self, cycle):
        return json.loads((self.state / f'{self.arm}-c{cycle}-search/passed.json').read_text())

    def owned_server(self):
        ready = self.root / 'owned-child.pid'
        reader, writer = os.pipe()
        os.set_blocking(reader, False)
        self.addCleanup(os.close, reader)
        program = """
import os, signal, sys, time
from pathlib import Path
child = os.fork()
if child == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    resident_weights = bytearray(8 * 1024 * 1024)
    Path(sys.argv[1]).write_text(str(os.getpid()))
else:
    os.close(int(sys.argv[2]))
while True:
    time.sleep(.05)
"""
        try:
            process = subprocess.Popen([sys.executable, '-c', program, str(ready), str(writer)],
                pass_fds=(writer,), start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            os.close(writer)
        def cleanup():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
        self.addCleanup(cleanup)
        until = time.monotonic() + 5
        while True:
            self.assertIsNone(process.poll(), 'Owned server exited before readiness')
            self.assertLess(time.monotonic(), until, 'Owned child did not become ready')
            try:
                child = int(ready.read_text())
            except (FileNotFoundError, ValueError):
                child = 0
            if child > 0:
                break
            time.sleep(.01)
        self.assertEqual(os.getpgid(child), process.pid)
        self.child_pipe = reader
        return process, child

    def owned_child_alive(self):
        # Only the child keeps this pipe writer. It never closes it itself, so
        # EOF proves process exit/resource release without relying on whether
        # PID 1 has reaped an orphan zombie. No process-table access is needed.
        try:
            return os.read(self.child_pipe, 1) != b''
        except BlockingIOError:
            return True

    def attach_real_close(self, process):
        resident = object.__new__(Experiment)
        resident.stop_monitor = threading.Event()
        resident.executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(resident.executor.shutdown, wait=True)
        resident.pool = BackendPool(['unused-loopback-backend'])
        resident.router = SimpleNamespace(shutdown=lambda: None, server_close=lambda: None)
        resident.processes = {'proposer': process}
        original = self.Engine.close
        def close(engine):
            if engine is self.engines[0]:
                Experiment.close(resident)
            original(engine)
        self.Engine.close = close
        return resident

    def test_medium_is_recorded_and_cannot_reuse_default_effort_plan(self):
        self.env['QWEN27B_REASONING_EFFORT'] = 'medium'
        self.run_controller()
        plan = json.loads((self.state / 'cycle-plan.json').read_text())
        self.assertEqual(plan['proposer']['reasoning_effort'], 'medium')
        self.assertEqual(self.search_receipt(1)['proposer_reasoning_effort'], 'medium')
        self.assertEqual(self.search_receipt(2)['proposer_reasoning_effort'], 'medium')
        self.env.pop('QWEN27B_REASONING_EFFORT')
        before = len(self.events)
        with self.assertRaisesRegex(ValueError, 'Saved cycle plan differs'):
            self.run_controller()
        self.assertEqual(len(self.events), before)

    def test_real_close_removes_parent_and_lingering_child_before_training(self):
        process, child = self.owned_server()
        self.assertTrue(self.owned_child_alive())
        resident = self.attach_real_close(process)
        original_command = self.command
        observed_training = []
        def command(args, env=None):
            if env and env['HYBRID_MODE'] == 'train' and Path(args[-1]).name == 'c2-train':
                self.assertIsNotNone(process.poll(), 'Server parent is still alive at training')
                self.assertFalse(self.owned_child_alive(), 'Lingering server child still owns memory at training')
                self.assertEqual(resident.processes, {})
                observed_training.append(True)
            return original_command(args, env)
        self.command = command
        self.run_controller()
        self.assertEqual(observed_training, [True])
        self.assertTrue((self.state / 'passed.json').exists())

    def test_real_stop_error_propagates_and_blocks_training(self):
        process, child = self.owned_server()
        self.attach_real_close(process)
        real_killpg = os.killpg
        def denied_owned_group(group, sig):
            if group == process.pid:
                raise PermissionError('controlled owned-group cleanup failure')
            return real_killpg(group, sig)
        with patch('two_gpu_search.os.killpg', side_effect=denied_owned_group):
            with self.assertRaisesRegex(PermissionError, 'owned-group cleanup failure'):
                self.run_controller()
        self.assertTrue(self.owned_child_alive())
        self.assertEqual([event for event in self.events if event[0] == 'train'], [('train', 'c1-train')])
        self.assertFalse((self.state / 'passed.json').exists())
        boundary = json.loads((self.state / 'c2-search-train-boundary.json').read_text())
        self.assertEqual(boundary['state'], 'failed')

    def test_27b_closes_before_training_restarts_and_records_evidence(self):
        self.run_controller()
        self.assertEqual(len(self.engines), 2)
        self.assertLess(self.events.index(('close-end', 'global_step_1')), self.events.index(('train', 'c2-train')))
        self.assertLess(self.events.index(('train', 'c2-train')), self.events.index(('initialize', 'global_step_2')))
        self.assertFalse(any(event[0] == 'park' for event in self.events))
        self.assertTrue(all('HYBRID_PERSISTENT_SLEEP_RECEIPT' not in row for row in self.training))
        self.assertTrue(self.training[1]['HYBRID_RESUME_CHECKPOINT'].endswith('global_step_1'))
        self.assertEqual(Path(self.training[1]['HARNESS_PATH']).read_text(), 'accepted global_step_1\n')
        plan = json.loads((self.state / 'cycle-plan.json').read_text())
        self.assertEqual(plan['search_train_boundary'], 'close')
        self.assertEqual({key: plan[key] for key in ('cycles', 'steps_per_cycle', 'train_batch', 'rollout_n',
            'search_iterations', 'proposals', 'scoring_puzzles', 'evaluation_puzzles', 'evaluation_attempts', 'seed')},
            dict(cycles=2, steps_per_cycle=1, train_batch=256, rollout_n=8, search_iterations=1,
                 proposals=3, scoring_puzzles=256, evaluation_puzzles=256, evaluation_attempts=8, seed=42))
        receipt = self.search_receipt(2)
        self.assertEqual(receipt['search_server_lifecycle'], 'restarted_after_training')
        self.assertFalse(receipt['continuous_from_previous_search'])
        self.assertEqual(receipt['closed_training_boundary']['state'], 'closed')
        self.assertEqual(receipt['previous_server_pids'], self.search_receipt(1)['server_pids'])
        self.assertNotEqual(receipt['server_pids'], receipt['previous_server_pids'])
        self.assertTrue((self.state / 'passed.json').exists())

    def test_five_cycles_two_iterations_six_slots_and_exact_resume(self):
        self.env.update(CYCLES='5', SEARCH_ITERS='2', QWEN27B_REASONING_EFFORT='medium',
                        LADDER_SEARCH_TRAIN_BOUNDARY='close')
        original_search = self.Engine.search
        iterations_seen = []
        def search(engine, mh, iterations):
            iterations_seen.append(iterations)
            original_search(engine, mh, iterations)
            return dict(candidates_evaluated=4, candidates_rejected=2, candidates_missing=1)
        self.Engine.search = search
        self.run_controller()
        self.assertEqual(iterations_seen, [2] * 5)
        self.assertEqual(len(self.engines), 5)
        for cycle in range(1, 6):
            receipt = self.search_receipt(cycle)
            self.assertEqual(receipt['search_iterations'], 2)
            self.assertEqual(receipt['candidates_requested'], 6)
            self.assertEqual(receipt['candidates_evaluated'] + receipt['candidates_rejected'], 6)
            self.assertEqual(receipt['puzzles_per_candidate'], 256)
            self.assertEqual(receipt['proposer_reasoning_effort'], 'medium')
            self.assertEqual(receipt['search_train_boundary'], 'close')
            if cycle > 1:
                self.assertEqual(receipt['search_server_lifecycle'], 'restarted_after_training')
                self.assertLess(self.events.index(('close-end', f'global_step_{cycle - 1}')),
                                self.events.index(('train', f'c{cycle}-train')))
                previous = self.state / f'c{cycle - 1}-accepted.py'
                self.assertEqual(previous.read_bytes(), (self.state / f'c{cycle}-trained-with.py').read_bytes())
                self.assertTrue(self.training[cycle - 1]['HYBRID_RESUME_CHECKPOINT'].endswith(f'global_step_{cycle - 1}'))
        self.assertTrue(self.training[-1]['HYBRID_SOURCE_CHECKPOINT'].endswith('global_step_5'))
        self.assertEqual((self.state / 'c5-accepted.py').read_bytes(), (self.state / 'final-harness.py').read_bytes())
        plan = json.loads((self.state / 'cycle-plan.json').read_text())
        self.assertEqual((plan['cycles'], plan['steps_per_cycle'], plan['search_iterations']), (5, 1, 2))
        self.assertEqual((plan['train_batch'], plan['rollout_n'], plan['evaluation_puzzles'], plan['evaluation_attempts']),
                         (256, 8, 256, 8))
        before = len(self.events)
        self.run_controller()
        self.assertEqual(len(self.events), before)
        self.env['SEARCH_ITERS'] = '1'
        with self.assertRaisesRegex(ValueError, 'Saved cycle plan differs'):
            self.run_controller()
        self.env['SEARCH_ITERS'] = '2'
        self.env.pop('QWEN27B_REASONING_EFFORT')
        with self.assertRaisesRegex(ValueError, 'Saved cycle plan differs'):
            self.run_controller()
        self.assertEqual(len(self.events), before)

    def test_4b_retains_sleep_and_refresh(self):
        self.arm = 'whale_qwen4b'
        self.run_controller()
        self.assertEqual(len(self.engines), 1)
        self.assertTrue(any(event[0] == 'park' for event in self.events))
        self.assertIn('HYBRID_PERSISTENT_SLEEP_RECEIPT', self.training[1])
        receipt = self.search_receipt(2)
        self.assertEqual(receipt['search_train_boundary'], 'sleep')
        self.assertEqual(receipt['search_server_lifecycle'], 'refreshed')
        self.assertTrue(receipt['continuous_from_previous_search'])
        self.assertIsNone(receipt['closed_training_boundary'])

    def test_explicit_sleep_override_is_recorded(self):
        self.env['LADDER_SEARCH_TRAIN_BOUNDARY'] = 'sleep'
        self.run_controller()
        self.assertEqual(len(self.engines), 1)
        self.assertEqual(self.search_receipt(2)['search_train_boundary'], 'sleep')
        self.assertTrue(self.search_receipt(2)['continuous_from_previous_search'])

    def test_close_failure_blocks_next_training(self):
        self.fail_close = True
        with self.assertRaisesRegex(RuntimeError, 'shutdown failed'):
            self.run_controller()
        self.assertEqual([event for event in self.events if event[0] == 'train'], [('train', 'c1-train')])
        boundary = json.loads((self.state / 'c2-search-train-boundary.json').read_text())
        self.assertEqual(boundary['state'], 'failed')
        self.assertFalse((self.state / 'passed.json').exists())

    def test_completed_phase_retry_reuses_c1_and_checks_new_engine_weights(self):
        self.fail_c2_once = True
        with self.assertRaisesRegex(RuntimeError, 'simulated OOM'):
            self.run_controller()
        self.run_controller()
        self.assertEqual([event for event in self.events if event[0] == 'train'],
                         [('train', 'c1-train'), ('train', 'c2-train'), ('train', 'c2-train')])
        self.assertEqual([event for event in self.events if event[0] == 'initialize'],
                         [('initialize', 'global_step_1'), ('initialize', 'global_step_2')])
        self.assertEqual(self.search_receipt(2)['search_server_lifecycle'], 'restarted_on_resume')
        self.assertFalse(self.search_receipt(2)['continuous_from_previous_search'])
        archived = list(self.state.glob('c2-train.unfinished-*'))
        self.assertEqual(len(archived), 1)
        self.assertEqual((archived[0] / 'oom-evidence').read_text(), 'preserved')
        self.assertTrue((self.state / 'passed.json').exists())
        before = len(self.events)
        self.run_controller()
        self.assertEqual(len(self.events), before, 'Fully completed phases must remain reusable')

    def test_final_evaluation_only_retry_does_not_start_search_engines(self):
        self.fail_eval_once = True
        with self.assertRaisesRegex(RuntimeError, 'evaluation interruption'):
            self.run_controller()
        self.assertEqual(len(self.engines), 2)
        before = list(self.events)
        self.run_controller()
        self.assertEqual(self.events[len(before):], [('eval', 'final-test')])
        self.assertEqual(len(self.engines), 2)
        archived = list(self.state.glob('final-test.unfinished-*'))
        self.assertEqual((archived[0] / 'evaluation-evidence').read_text(), 'preserved')
        self.assertEqual(self.search_receipt(2)['search_server_lifecycle'], 'restarted_after_training')
        self.assertTrue((self.state / 'passed.json').exists())

    def test_completed_c1_retry_still_rejects_changed_frozen_proposer(self):
        self.fail_c2_once = True
        with self.assertRaisesRegex(RuntimeError, 'simulated OOM'):
            self.run_controller()
        self.change_proposer = True
        with self.assertRaisesRegex(RuntimeError, 'Frozen proposer weights changed'):
            self.run_controller()
        self.assertFalse((self.state / f'{self.arm}-c2-search/passed.json').exists())
        self.assertFalse((self.state / 'passed.json').exists())

    def test_frozen_proposer_change_blocks_restarted_search(self):
        self.change_proposer = True
        with self.assertRaisesRegex(RuntimeError, 'Frozen proposer weights changed'):
            self.run_controller()
        self.assertFalse((self.state / f'{self.arm}-c2-search/passed.json').exists())
        self.assertTrue(all(engine.closed for engine in self.engines))

    def test_stale_solver_blocks_restarted_search(self):
        self.stale_solver = True
        with self.assertRaisesRegex(RuntimeError, 'solver weights did not change'):
            self.run_controller()
        self.assertFalse((self.state / 'passed.json').exists())

    def test_changed_or_legacy_plan_is_rejected_without_reusing_phases(self):
        self.run_controller()
        marker = self.state / 'cycle-plan.json'
        plan = json.loads(marker.read_text())
        before = len(self.events)
        legacy = dict(plan)
        del legacy['search_train_boundary']
        marker.write_text(json.dumps(legacy))
        with self.assertRaisesRegex(ValueError, 'Saved cycle plan differs'):
            self.run_controller()
        marker.write_text(json.dumps(plan))
        self.env['LADDER_SEARCH_TRAIN_BOUNDARY'] = 'sleep'
        with self.assertRaisesRegex(ValueError, 'Saved cycle plan differs'):
            self.run_controller()
        self.assertEqual(len(self.events), before)


if __name__ == '__main__':
    unittest.main()
