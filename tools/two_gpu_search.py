"""Two-H100 candidate scoring and sleep/wake search runner.

Uses a completed solver checkpoint and the arm's proposer. The optional
benchmark replays saved candidates before two real search iterations.
Owned subprocesses are cleaned up; the allocation is never signalled.

Proposer rungs (PROPOSER_BACKEND / PROPOSER_MODEL_PATH from ladder/arm_env.sh):
  local  a vLLM proposer server; "@checkpoint" means the solver checkpoint
         being searched (the self rung). With two solver replicas it shares
         GPU 1 with solver 1 through sleep/wake.
  api    no local proposer server (DeepSeek through LiteLLM); both solver
         replicas stay awake the whole phase.
LADDER_SOLVER_REPLICAS=1 keeps a single solver replica (the 4090 mini run);
LADDER_SHARE_ONE_GPU=1 places every server on the one assigned GPU.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import ladder_prompt
from qwen27b_reasoning import medium_write_gate
from candidate_containment import (evidence_dir, quarantine, run_worker,
                                   timeout_setting, validate_candidate, resource_policy, read_json_bounded, ResourceExceeded)
from switch_router import BackendPool, start_router


class Experiment:
    def __init__(self):
        timeout_setting('LADDER_CANDIDATE_VALIDATION_TIMEOUT', 30)
        timeout_setting('LADDER_CANDIDATE_SCORE_TIMEOUT', 600)
        resource_policy('validate')
        resource_policy('score')
        self.out = Path(os.environ['SWITCH_OUT'])
        self.out.mkdir(parents=True, exist_ok=True)
        self.processes = {}
        self.launch_counts = {}
        self.lock = threading.Lock()
        self.gpus = os.environ['LADDER_JOB_GPUS'].split(',')
        if os.environ.get('LADDER_SHARE_ONE_GPU') == '1':
            assert len(self.gpus) == 1, self.gpus
            self.gpus = self.gpus * 2
        assert len(self.gpus) == 2, self.gpus
        self.replicas = int(os.environ.get('LADDER_SOLVER_REPLICAS', '2'))
        assert self.replicas in (1, 2), self.replicas
        self.local_proposer = os.environ.get('PROPOSER_BACKEND', 'local') == 'local'
        # Sleep/wake is needed only when solver 1 and the proposer share GPU 1.
        self.switching = self.local_proposer and self.replicas == 2
        self.proposals = int(os.environ.get('PROPOSALS_PER_ITER', '3'))
        self.limit = int(os.environ.get('LADDER_MH_LIMIT', '256'))
        base = int(os.environ['SOLVER_PORT'])
        self.ports = {'solver0': base + 3, 'solver1': base + 4,
                      'proposer': int(os.environ['PROPOSER_PORT'])}
        self.pool = BackendPool([self.url('solver0'), self.url('solver1')][:self.replicas])
        self.checkpoint = Path(os.environ['SWITCH_CHECKPOINT']) / 'hf'
        assert (self.checkpoint / '.merge_complete').exists()
        self.reference = Path(os.environ['SWITCH_REFERENCE_RUN']) if os.environ.get('SWITCH_REFERENCE_RUN') else None
        self.config = json.loads(Path(os.environ['SWITCH_CONFIG']).read_text())
        self.config['models'][0]['batch_concurrency'] = 256
        self.router = start_router(base, self.pool)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.phase = 'initializing'
        self.stop_monitor = threading.Event()
        self.model_checks = {}

    def event(self, event, **fields):
        record = dict(time=time.time(), event=event, **fields)
        with self.lock:
            with (self.out / 'timing.jsonl').open('a') as f:
                f.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)

    def status(self, message):
        self.phase = message
        (self.out / 'status').write_text(message + '\n')
        self.event('status', message=message)

    def url(self, name):
        return f'http://127.0.0.1:{self.ports[name]}'

    def request(self, name, path, data=None, timeout=180):
        req = urllib.request.Request(self.url(name) + path, data=data,
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
            return json.loads(raw) if raw else None

    def wait_ready(self, name, timeout=2700):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.processes[name].poll() is not None:
                raise RuntimeError(f'{name} exited: inspect server logs')
            try:
                self.request(name, '/v1/models', timeout=5)
                return
            except (OSError, ValueError):
                time.sleep(2)
        raise TimeoutError(f'{name} startup exceeded {timeout}s')

    def start(self, name):
        assert name not in self.processes
        proposer = name == 'proposer'
        model = os.environ['PROPOSER_MODEL_PATH'] if proposer else str(self.checkpoint)
        if model == '@checkpoint':
            model = str(self.checkpoint)
        served = 'proposer' if proposer else os.environ['SOLVER_SERVED_NAME']
        utilization = os.environ.get('PROPOSER_GPU_UTIL' if proposer else 'SOLVER_GPU_UTIL', '0.75')
        cmd = ['vllm', 'serve', model, '--host', '127.0.0.1', '--port', str(self.ports[name]),
               '--served-model-name', served, '--tensor-parallel-size', '1',
               '--gpu-memory-utilization', utilization, '--enable-sleep-mode',
               '--max-model-len', os.environ.get('PROPOSER_MAX_MODEL_LEN', '131072') if proposer
               else os.environ.get('SOLVER_MAX_MODEL_LEN', '32768'),
               '--enable-prefix-caching', '--trust-remote-code', '--gdn-prefill-backend', 'triton']
        if proposer:
            cmd += ['--enable-auto-tool-choice', '--tool-call-parser', os.environ.get('TOOL_CALL_PARSER', 'qwen3_coder'),
                    '--reasoning-parser', os.environ.get('REASONING_PARSER', 'qwen3')]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=self.gpus[0 if name == 'solver0' else 1],
                   VLLM_SERVER_DEV_MODE='1')
        self.launch_counts[name] = self.launch_counts.get(name, 0) + 1
        logfile = self.out / f'{name}-{self.launch_counts[name]}.log'
        started = time.monotonic()
        self.event('server_start_begin', name=name, logfile=str(logfile))
        with logfile.open('w') as log:
            self.processes[name] = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                   start_new_session=True)
        self.wait_ready(name)
        self.event('server_start', name=name, seconds=time.monotonic()-started,
                   pid=self.processes[name].pid, command=cmd)

    def stop(self, name):
        process = self.processes.pop(name, None)
        if process is None:
            return
        # start_new_session creates a private group. No pkill, no Slurm signals.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
        # Reap lingering engine descendants in this invocation's process group.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(2)

    def sleep(self, name):
        started = time.monotonic()
        self.request(name, '/sleep?level=1', data=b'')
        assert self.request(name, '/is_sleeping')['is_sleeping'] is True
        self.event('sleep', name=name, seconds=time.monotonic()-started)

    def wake(self, name):
        started = time.monotonic()
        self.request(name, '/wake_up', data=b'')
        assert self.request(name, '/is_sleeping')['is_sleeping'] is False
        self.event('wake', name=name, seconds=time.monotonic()-started)

    def check_model(self, name):
        """Deterministic short request checks engine usability before/after sleep."""
        payload = dict(model='proposer' if name == 'proposer' else os.environ['SOLVER_SERVED_NAME'],
                       messages=[dict(role='user', content='Reply with the word ready.')],
                       max_tokens=16, temperature=0, seed=42, stream=False)
        result = self.request(name, '/v1/chat/completions', json.dumps(payload).encode())
        assert result.get('choices'), result
        message = result['choices'][0]['message']
        digest = hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()
        previous = self.model_checks.setdefault(name, digest)
        self.event('model_check', name=name, response_sha256=digest,
                   matches_first=previous == digest, usage=result.get('usage'))
        if previous != digest:
            raise RuntimeError(f'{name} deterministic check changed after transition')

    def to_scoring(self, mode):
        started = time.monotonic()
        # Objects built without __init__ (unit tests) keep the H100 behaviour.
        if not getattr(self, 'switching', True):
            self.pool.enable(list(range(self.replicas)))
            self.event('transition_to_scoring', mode='none', seconds=time.monotonic()-started)
            return
        if mode == 'restart':
            self.stop('proposer')
            self.start('solver1')
        else:
            self.sleep('proposer')
            self.wake('solver1')
        self.check_model('solver1')
        self.pool.enable([0, 1])
        self.event('transition_to_scoring', mode=mode, seconds=time.monotonic()-started)

    def to_proposing(self, mode):
        started = time.monotonic()
        if not getattr(self, 'switching', True):
            self.event('transition_to_proposing', mode='none', seconds=time.monotonic()-started)
            return
        self.pool.drain(1)
        if mode == 'restart':
            self.stop('solver1')
            self.start('proposer')
        else:
            self.sleep('solver1')
            self.wake('proposer')
        self.check_model('proposer')
        self.phase = 'proposing'
        self.event('transition_to_proposing', mode=mode, seconds=time.monotonic()-started)

    def monitor(self):
        while not self.stop_monitor.wait(5):
            record = dict(time=time.time(), phase=self.phase, router=self.pool.snapshot())
            try:
                record['gpu'] = subprocess.check_output(['nvidia-smi', '-i', ','.join(dict.fromkeys(self.gpus)),
                    '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
                    text=True, timeout=5)
                for name in ('solver0', 'solver1'):
                    if name in self.processes:
                        with urllib.request.urlopen(self.url(name)+'/metrics', timeout=2) as r:
                            lines = r.read().decode().splitlines()
                            record[name] = [x for x in lines if x.startswith('vllm:') and
                                any(k in x.split('{')[0] for k in ('num_requests_running', 'num_requests_waiting',
                                    'generation_tokens_total', 'kv_cache_usage_perc', 'num_preemptions_total'))]
            except Exception as exc:
                record['monitor_error'] = str(exc)
            with (self.out/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')

    def validate_scores(self, logs, names):
        for name in names:
            values = list(Path(logs).glob(f'*/{name}/*/val.json'))
            assert len(values) == 1, (name, values)
            value = read_json_bounded(values[0])
            assert value['num_examples'] == self.limit, (value['num_examples'], self.limit)
            assert value['metadata']['assistant_token_budget'] == 8129

    def contained_score(self, sweep, config, name, path, logs):
        directory = evidence_dir(logs, name, 'scoring')
        quarantine(logs, name, directory)
        staged = directory / 'scores'
        outcome = run_worker(dict(action='score', module=sweep.__module__, function=sweep.__name__,
            config=config, name=name, path=str(Path(path).resolve()), logs=str(staged)), directory,
            timeout_setting('LADDER_CANDIDATE_SCORE_TIMEOUT', 600))
        if outcome['status'] == 'ok':
            try:
                self.verify_candidate_result(config, name, staged, outcome.get('rows'))
                # Publish only complete, verified candidate directories. Evidence
                # and partial outputs stay outside logs even on worker death.
                for source in staged.glob(f'*/{name}'):
                    target = Path(logs) / source.parent.name / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source.rename(target)
                outcome['status'] = 'evaluated'
            except (ValueError, KeyError, TypeError, OSError, OverflowError, RecursionError) as exc:
                if isinstance(exc, ResourceExceeded):
                    outcome.update(status='rejected_resource_limit', reason=str(exc), resource=exc.details)
                else:
                    outcome.update(status='rejected_evaluation', reason=str(exc))
                quarantine(logs, name, directory / 'publication-failure')
        outcome['harness'] = name
        (directory / 'outcome.json').write_text(json.dumps(outcome, indent=2) + '\n')
        self.event('candidate_outcome', **outcome)
        return outcome

    def verify_candidate_result(self, config, name, logs, rows):
        expected = {}
        evaluation = config.get('eval', {})
        if evaluation.get('assistant_token_budget', 8129) != 8129:
            raise ValueError('Assistant token budget must remain 8129')
        models = config.get('models') or [evaluation.get('llm') or {'model': 'mock'}]
        seeds = config.get('seeds', [int(evaluation.get('seed', 42))])
        for profile, profile_config in config['task_profiles'].items():
            for model in models:
                short = str(model.get('model', 'mock')).split('/')[-1].lower()
                for seed in seeds:
                    leaf = short if int(seed) == 42 else f'{short}_seed{int(seed)}'
                    relative = Path(profile) / name / leaf / 'val.json'
                    expected[str(relative)] = (int(profile_config.get('limit', evaluation.get('limit', 256))),
                                              f'{profile}/{name}/{short}_seed{int(seed)}')
        if not expected or not isinstance(rows, list) or len(rows) != len(expected):
            raise ValueError('Missing or partial sweep outcomes')
        if any(not isinstance(row, (list, tuple)) or len(row) != 2 or row[1] is not True for row in rows):
            raise ValueError('Candidate sweep reported failure or malformed outcomes')
        if sorted(row[0] for row in rows) != sorted(desc for _, desc in expected.values()):
            raise ValueError('Sweep outcome names differ from requested evaluations')
        found = {str(p.relative_to(logs)) for p in Path(logs).rglob('val.json')}
        if found != set(expected):
            raise ValueError('Missing, partial, or unexpected score files')
        for relative, (count, _) in expected.items():
            value = read_json_bounded(Path(logs) / relative)
            if not isinstance(value, dict):
                raise ValueError('Score document must be an object')
            if type(value.get('num_examples')) is not int or value['num_examples'] != count:
                raise ValueError('Incomplete evaluation count')
            if value['metadata']['assistant_token_budget'] != 8129:
                raise ValueError('Assistant token budget changed')
            for key in ('success_rate', 'mean_turn_count', 'avg_reward'):
                metric = value[key]
                if isinstance(metric, bool) or not isinstance(metric, (int, float)) or not math.isfinite(metric):
                    raise ValueError(f'Invalid {key}')
            if not 0 <= value['success_rate'] <= 1 or value['mean_turn_count'] < 0:
                raise ValueError('Invalid score range')

    def score(self, sweep, config, harnesses, logs, overlap=False, mode='sleep'):
        self.status(f'{self.phase.split(":")[0]}: candidate scoring ({mode}, overlap={overlap})')
        started = time.monotonic()
        before = self.pool.snapshot()
        transition = self.executor.submit(self.to_scoring, mode) if overlap else None
        if not overlap:
            self.to_scoring(mode)
        rows = []
        try:
            for name, path in harnesses:
                self.event('candidate_score_begin', harness=name)
                result = self.contained_score(sweep, copy.deepcopy(config), name, path, logs)
                # Requests already accepted by the parent router survive worker
                # death. Finish them before giving the next worker its deadline.
                self.pool.wait_idle()
                if self.pool.snapshot()['failed'] != before['failed']:
                    raise RuntimeError('Solver HTTP request failure')
                rows.append(result)
                if name == 'h0' and result['status'] != 'evaluated':
                    raise RuntimeError(f"Baseline h0 failed: {result['status']}: {result.get('reason', '')}")
        finally:
            if transition:
                transition.result()
        after = self.pool.snapshot()
        if any(row['status'] == 'evaluated' for row in rows):
            assert all(after['completed'][i] > before['completed'][i] for i in range(self.replicas)), 'Every solver replica must serve requests'
        for name, process in self.processes.items():
            if process.poll() is not None:
                raise RuntimeError(f'Shared server exited during scoring: {name}')
        self.check_model('solver0')
        self.event('scoring_with_transition', seconds=time.monotonic()-started, mode=mode,
                   overlap=overlap, before=before, after=after)
        self.to_proposing(mode)
        self.event('complete_round_trip', seconds=time.monotonic()-started, mode=mode, overlap=overlap)
        return rows

    def run_search(self, iterations=1):
        from meta_harness import meta_harness_chess_puzzle as mh
        self.status(f'search: initialize {self.replicas} solver replica(s), proposer={os.environ.get("PROPOSER_BACKEND", "local")}')
        self.start('solver0')
        self.check_model('solver0')
        if self.local_proposer:
            self.start('proposer')
            self.check_model('proposer')
        threading.Thread(target=self.monitor, daemon=True).start()
        if self.switching:
            self.sleep('proposer')
            self.start('solver1')
            self.check_model('solver1')
            self.sleep('solver1')
            self.wake('proposer')
        elif self.replicas == 2:
            self.start('solver1')
            self.check_model('solver1')
        pids = {name: proc.pid for name, proc in self.processes.items()}
        outcome = self.real_search(mh, iterations=iterations, baseline_two_gpu=True)
        assert all(self.processes[name].pid == pid for name, pid in pids.items())
        (self.out/'passed.json').write_text(json.dumps(dict(passed=True,
            search_iterations=iterations, candidates_requested=self.proposals*iterations,
            puzzles_per_candidate=self.limit, server_pids=pids, **outcome), indent=2)+'\n')
        self.status('search passed; allocation retained')

    def run(self):
        from meta_harness import meta_harness_chess_puzzle as mh
        if self.reference is None:
            raise ValueError('Benchmark requires SWITCH_REFERENCE_RUN')
        self.status('switch experiment: initializing independent servers')
        self.start('solver0')
        self.start('proposer')
        stable_solver_pid = self.processes['solver0'].pid
        self.check_model('solver0')
        self.check_model('proposer')
        threading.Thread(target=self.monitor, daemon=True).start()
        candidates = [(n, self.reference/'harnesses'/n/'harness.py') for n in ('h1','h2','h3')]
        for _, path in candidates:
            assert path.is_file(), path
        self.event('inputs', checkpoint=str(self.checkpoint), gpu_memory_utilization=.75,
                   candidates={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in candidates},
                   config=self.config)
        def matched_score(logs, **kwargs):
            rows = self.score(mh.run_sweep, self.config, candidates, logs, **kwargs)
            if (len(rows) != len(candidates)
                    or {row.get('harness') for row in rows} != {name for name, _ in candidates}
                    or any(row.get('status') != 'evaluated' for row in rows)):
                raise RuntimeError('Matched benchmark requires every candidate evaluated')
        self.phase = 'matched-restart'
        matched_score(self.out/'matched-restart', mode='restart')
        self.status('switch experiment: initialize sleeping second solver once')
        self.sleep('proposer')
        self.start('solver1')
        self.check_model('solver1')
        self.sleep('solver1')
        self.wake('proposer')
        for label, overlap in [('matched-sleep', False), ('matched-sleep-overlap', True)]:
            self.phase = label
            matched_score(self.out/label, overlap=overlap)
            assert self.processes['solver0'].pid == stable_solver_pid
        (self.out/'matched-passed.json').write_text(json.dumps({'passed':True, 'cases':3,
            'candidate_rollouts_per_case':768, 'solver0_pid':stable_solver_pid}, indent=2))
        self.real_search(mh)
        assert self.processes['solver0'].pid == stable_solver_pid
        (self.out/'passed.json').write_text(json.dumps({'passed':True, 'matched_cases':3,
            'real_search_iterations':2, 'solver0_pid':stable_solver_pid}, indent=2))
        self.status('switch experiment passed; allocation retained')

    def real_search(self, mh, iterations=2, baseline_two_gpu=False):
        attrs = ('render_task_prompt', 'run_sweep', 'validate_candidate', 'PROPOSER_SYSTEM_PROMPT', 'PROMPT_ONLY')
        saved = {key: getattr(mh, key) for key in attrs}
        argv = sys.argv[:]
        try:
            return self._real_search(mh, iterations=iterations, baseline_two_gpu=baseline_two_gpu)
        finally:
            for key, value in saved.items():
                setattr(mh, key, value)
            sys.argv = argv

    def _real_search(self, mh, iterations=2, baseline_two_gpu=False):
        self.status(f'real-search: {iterations} feedback-driven iterations')
        proxy_config = self.out/'litellm.json'
        proxy_config.write_bytes(subprocess.check_output([sys.executable,
            str(Path(os.environ['LADDER_HOME'])/'tools/make_litellm_config.py')]))
        with (self.out/'litellm.log').open('w') as log:
            self.processes['proxy'] = subprocess.Popen(['litellm','--config',str(proxy_config),
                '--host','127.0.0.1','--port',os.environ['LITELLM_PORT']], stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
        end = time.monotonic()+120
        while True:
            try:
                with urllib.request.urlopen('http://127.0.0.1:'+os.environ['LITELLM_PORT']+'/health/liveliness',timeout=3):
                    break
            except OSError:
                if time.monotonic()>end or self.processes['proxy'].poll() is not None:
                    raise RuntimeError('Local proposer proxy did not start')
                time.sleep(2)
        medium_write_gate(self.out, proxy_config)
        run_name = os.environ.get('LADDER_CYCLE_SEARCH_NAME') or 'mh-switch-'+os.environ['SLURM_JOB_ID']+'-'+self.out.name
        sys.argv = [sys.argv[0], '--run-name',run_name,'--config',os.environ['SWITCH_CONFIG'],
            '--iterations',str(iterations),'--proposals-per-iter',str(self.proposals),'--proposer-model','ladder-proposer',
            '--proposer-effort','','--propose-timeout',os.environ.get('PROPOSER_TIMEOUT','1200'),
            '--early-stop-success-rate','0']
        args = mh.parse_args()
        run_dir = mh.get_run_dir(run_name).absolute()
        (self.out/'harness-run-dir').write_text(str(run_dir.resolve())+'\n')
        sweep = mh.run_sweep
        def bounded_validation(run_dir, name):
            return validate_candidate(run_dir, name, module=mh.__name__, prompt_only=mh.PROMPT_ONLY)
        mh.validate_candidate = bounded_validation
        ladder_prompt.install(mh, run_dir)
        mh.PROMPT_ONLY = False
        def wrapped(config, harnesses, logs_dir, *, force=False):
            config = copy.deepcopy(config)
            if all(name == 'h0' for name,_ in harnesses):
                if baseline_two_gpu:
                    config['models'][0]['batch_concurrency'] = 256
                    return self.score(sweep,config,harnesses,logs_dir,overlap=False)
                config['models'][0]['batch_concurrency'] = 128
                results = [self.contained_score(sweep, config, name, path, logs_dir) for name, path in harnesses]
                if any(row['status'] != 'evaluated' for row in results):
                    raise RuntimeError(f'Baseline h0 failed: {results}')
                return results
            config['models'][0]['batch_concurrency'] = 256
            return self.score(sweep,config,harnesses,logs_dir,overlap=False)
        mh.run_sweep = wrapped
        mh.run_evolve(args)
        summary = run_dir/'logs/evolution_summary.jsonl'
        rows = [json.loads(x) for x in summary.read_text().splitlines()] if summary.exists() else []
        names = {r['harness'] for r in rows if r.get('status')=='evaluated'}
        # WHALE checks membership in each iteration's assigned slots. Its IDs
        # follow existing folders, so a rejected stray folder can leave gaps.
        self.validate_scores(run_dir/'logs', names)
        # Invalid proposals are skipped and recorded by WHALE's patched loop
        # (patches/candidate-validation.patch); nothing is repaired or retried.
        invalid = [r for r in rows if str(r.get('status', '')).startswith('rejected')]
        rejected_slots = {(r['iteration'], r['harness']) for r in invalid if r.get('requested_slot', True)}
        evaluated_slots = {(r['iteration'], r['harness']) for r in rows if r.get('status') == 'evaluated'}
        if len(evaluated_slots) + len(rejected_slots) != self.proposals * iterations:
            raise RuntimeError('Candidate slot accounting incomplete: inspect evolution_summary.jsonl')
        outcome = dict(candidates_evaluated=len(evaluated_slots), candidates_rejected=len(rejected_slots),
                       candidates_missing=sum(r.get('status') == 'rejected_missing' for r in invalid),
                       rejected_reasons=[r.get('reason', '') for r in invalid],
                       accepted_harness=(run_dir/'logs/accepted_harness.txt').read_text().strip())
        self.event('search_outcome', **outcome)
        return outcome

    def close(self):
        self.stop_monitor.set()
        self.executor.shutdown(wait=True)
        with self.pool.condition:
            self.pool.closed = True
            self.pool.condition.notify_all()
        self.router.shutdown()
        self.router.server_close()
        for name in list(self.processes):
            self.stop(name)


if __name__ == '__main__':
    experiment = Experiment()
    try:
        if os.environ.get('SWITCH_MODE', 'search') == 'benchmark':
            experiment.run()
        else:
            experiment.run_search(iterations=int(os.environ.get('SWITCH_ITERATIONS', '1')))
    except BaseException as exc:
        experiment.event('failure', type=type(exc).__name__, message=str(exc))
        raise
    finally:
        experiment.close()
