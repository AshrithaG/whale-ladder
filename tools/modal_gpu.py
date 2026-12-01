"""One bounded Modal GPU validation using the saved CPU image.

Default: print the plan locally. --launch spends credits; obtain approval first.
The prepared experiment source is never replaced by the local checkout.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

IMAGE_ID = 'im-1uRsQ0NES8BmdMyIrsoQSR'
RUNTIME_REVISION = '877a4f4466533c0f0879a65ba565a7803afe00f5'
WORK_ROOT = '/opt/whale-work'
CODE_ROOT = '/opt/whale-ladder'
RESOURCES = dict(gpu='H100!:2', cpu=(24, 24), memory=(262144, 262144),
                 ephemeral_disk=524288, timeout=13800, startup_timeout=600,
                 max_containers=1, min_containers=0, buffer_containers=0,
                 retries=0, single_use_containers=True)
ARMS = ('whale_qwen4b', 'whale_qwen27b', 'whale_self', 'whale_deepseek', 'rsft_only')
# Modal Secret holding SAIL_API_KEY (or the key of DEEPSEEK_PROVIDER) for the API arm.
API_SECRET = 'whale-ladder-sail'
# Standard per-second prices for the two H100s, 24 cores and 256 GiB request.
HOURLY_ESTIMATE_USD = 3600 * (2 * 0.001097 + 24 * 0.0000131 + 256 * 0.00000222)


def profile_schedule(home, profile):
    """The schedule the profile actually sets, read the way arm_env.sh sources it."""
    out = subprocess.check_output(['bash', '-c', 'set -a; LADDER_HOME="$1"; source "$1/ladder/profiles/$2.env"; '
        'for v in CYCLES STEPS_PER_CYCLE SEARCH_ITERS PROPOSALS_PER_ITER LADDER_MH_LIMIT HYBRID_TRAIN_BATCH '
        'HYBRID_ROLLOUT_N HYBRID_EVAL_PUZZLES HYBRID_EVAL_ATTEMPTS; do echo "$v=${!v:-}"; done',
        'schedule', str(home), profile], text=True)
    v = dict(line.split('=', 1) for line in out.splitlines())
    n = lambda key, default=None: int(v[key] or default)
    return dict(cycles=n('CYCLES'), training_steps_per_cycle=n('STEPS_PER_CYCLE'),
        training_puzzles_per_step=n('HYBRID_TRAIN_BATCH', 256), training_attempts=n('HYBRID_ROLLOUT_N', 8),
        search_iterations_per_cycle=n('SEARCH_ITERS'), candidate_slots_per_iteration=n('PROPOSALS_PER_ITER'),
        scoring_puzzles=n('LADDER_MH_LIMIT'), scoring_attempts=1,
        final_test_puzzles=n('HYBRID_EVAL_PUZZLES', 256), final_test_attempts=n('HYBRID_EVAL_ATTEMPTS', 8))


def prepare_plan(trial, cpu_receipt=None, arm='whale_qwen4b', profile='modal-smoke', hours=None, attempt=0):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,49}', trial):
        raise ValueError('Trial must be 1–50 lowercase letters, digits or hyphens')
    if arm not in ARMS or not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,49}', profile):
        raise ValueError('Unknown arm or invalid profile name')
    if attempt < 0:
        raise ValueError('Attempt must be 0 (fresh) or a positive resume number')
    resources = dict(RESOURCES)
    if hours is not None:
        if not 1 <= hours <= 24:
            raise ValueError('Hours must be within Modal\'s 1–24 hour function timeout')
        resources['timeout'] = int(hours * 3600)
    home = Path(__file__).resolve().parents[1]
    if not (home / 'ladder/profiles' / f'{profile}.env').is_file():
        raise ValueError(f'No profile ladder/profiles/{profile}.env')
    image_id, runtime_revision = IMAGE_ID, RUNTIME_REVISION
    model_volume_id = results_volume_id = None
    if cpu_receipt:
        prepared = json.loads(cpu_receipt.read_text())
        if prepared.get('cpu_installation_passed') is not True:
            raise ValueError('CPU receipt does not report a successful installation')
        if prepared.get('data_fingerprint') != '91c2fe70efad772c':
            raise ValueError('CPU receipt uses a different dataset')
        image_id = prepared['modal_image_id']
        runtime_revision = prepared.get('source_revision') or prepared['revision']
        if prepared.get('revision', runtime_revision) != runtime_revision:
            raise ValueError('CPU receipt source revision differs from the audited image')
        model_volume_id = prepared.get('model_volume_id')
        results_volume_id = prepared.get('write_probe_volume_id')
    if not re.fullmatch(r'[0-9a-f]{40}', runtime_revision):
        raise ValueError('CPU runtime must use a full commit SHA')
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=home)
    # Check the actual files the image will execute, not just the branch name.
    paths = git('ls-tree', '-r', '--name-only', runtime_revision,
                'ladder', 'setup', 'tools', 'patches').decode().splitlines()
    hashes = {}
    for name in paths:
        content = git('show', f'{runtime_revision}:{name}')
        if (home / name).read_bytes() != content:
            raise ValueError(f'{name} differs from the prepared image; reconcile runtime before launch')
        hashes[name] = hashlib.sha256(content).hexdigest()
    sources = {name: (home / 'tools' / name).read_text()
               for name in ('modal_gpu.py', 'modal_gpu_probe.py')}
    return dict(trial=trial, image_id=image_id, runtime_revision=runtime_revision,
        launcher_checkout_revision=git('rev-parse', 'HEAD').decode().strip(),
        launcher_checkout_status=git('status', '--porcelain').decode(),
        launcher_sha256={n: hashlib.sha256(s.encode()).hexdigest() for n, s in sources.items()},
        runtime_source_sha256=hashes, resources=resources,
        results_volume=f'whale-ladder-gpu-{trial}', models_volume='whale-ladder-candidate-models',
        model_volume_id=model_volume_id, results_volume_id=results_volume_id,
        mount='/opt/whale-work/runs', arm=arm, profile=profile, attempt=attempt,
        api_secret=API_SECRET if arm == 'whale_deepseek' else None,
        schedule=profile_schedule(home, profile),
        logging=dict(heartbeat_seconds=10, rollout_completion_counters=True,
            resource_and_inference_metrics=True, full_parameter_checksums=True),
        soft_deadline_seconds=resources['timeout'] - 600, hourly_estimate_usd=HOURLY_ESTIMATE_USD,
        compute_estimate_usd=round(HOURLY_ESTIMATE_USD * resources['timeout'] / 3600, 2),
        cost_note='GPU estimate at the full timeout, not a provider-enforced dollar cap; storage/egress '
                  'are additional. Proposer API spend is capped separately by LADDER_MAX_USD.'), sources


def run_gpu(plan, sources, results):
    # Serialized from this launcher. Keep provider imports/environment in the parent.
    import hashlib
    import json
    import os
    from pathlib import Path
    import shutil
    import signal
    import subprocess
    import time
    import traceback

    root, code = Path(WORK_ROOT), Path(CODE_ROOT)
    out = root / 'runs'
    control = out / 'modal-control'
    attempt = plan.get('attempt', 0)
    if attempt and not plan.get('start_without_state'):
        # A resume is a new, numbered attempt; run_cycles.sh continues from the
        # saved state. Earlier attempts' records are kept, renamed.
        prior = json.loads((control / 'plan.json').read_text()).get('attempt', 0)
        if prior >= attempt:
            raise FileExistsError(f'Attempt {attempt} already started on this volume')
        control.rename(out / f'modal-control-attempt{prior}')
    # A committed marker refuses duplicate invocation/preemption replay, rather
    # than silently adding training or proposal opportunities.
    control.mkdir(exist_ok=False)
    def publish(path, value):
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, indent=2) + '\n')
        temporary.replace(path)
    def write(name, value):
        publish(control / name, value)
    write('plan.json', plan)
    for name, source in sources.items():
        if hashlib.sha256(source.encode()).hexdigest() != plan['launcher_sha256'][name]:
            raise RuntimeError(f'Launcher hash mismatch: {name}')
        (control / name).write_text(source)
    write('started.json', dict(started_unix=time.time(), task_id=os.environ.get('MODAL_TASK_ID')))
    results.commit()
    began = time.monotonic()
    deadline = began + plan['soft_deadline_seconds']
    env = dict(os.environ)
    for key in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(key, None)
    env.update(LADDER_ROOT=str(root), LADDER_HOME=str(code), LADDER_MODEL_CACHE='/models/hf',
        LADDER_GCC_MODULE='', LADDER_ALLOW_NO_SLURM='1', PROFILE=plan['profile'],
        CC='/usr/bin/gcc', CXX='/usr/bin/g++', CUDAHOSTCXX='/usr/bin/g++',
        PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1',
        CHESS_DATA_FINGERPRINT='91c2fe70efad772c',
        PATH=str(root / 'venv/bin') + ':' + env['PATH'],
        LD_LIBRARY_PATH=str(root / 'conda/lib') + ':' + env.get('LD_LIBRARY_PATH', ''))
    python = str(root / 'venv/bin/python')
    phase = 'identity'
    observer = None
    self_mode = plan.get('self_mode')
    commit_request = root / 'pending-volume-commit'
    if self_mode:
        env.update(ARM='whale_self', LADDER_CHECK_OUT=str(control / 'proposer-check'),
                   LADDER_PHASE_DEADLINE_UNIX=str(int(time.time() + plan['soft_deadline_seconds'] - 300)))
        if self_mode == 'pilot':
            env['LADDER_PAUSE_AFTER_CYCLE'] = '1'

    def command(name, argv):
        nonlocal phase
        phase = name
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Trial soft deadline reached')
        write('status.json', dict(phase=name, started_unix=time.time(), argv=argv))
        print(f'Modal validation phase: {name}', flush=True)
        started = time.monotonic()
        status, failure = None, None
        # The log goes straight to persistent storage, including subprocess
        # output produced immediately before a crash or disconnect.
        try:
            with (control / f'{name}.log').open('x') as log:
                process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True, cwd=code)
                try:
                    if name == 'cycles' and self_mode:
                        while process.poll() is None:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise subprocess.TimeoutExpired(argv, plan['soft_deadline_seconds'])
                            if commit_request.exists():
                                results.commit()
                                commit_request.unlink()
                            try:
                                process.wait(timeout=min(2, remaining))
                            except subprocess.TimeoutExpired:
                                pass
                        status = process.returncode
                    else:
                        status = process.wait(timeout=remaining)
                except BaseException:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=90)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=10)
                    except ProcessLookupError:
                        pass
                    raise
        except BaseException as exc:
            failure = dict(type=type(exc).__name__, message=str(exc))
            raise
        finally:
            with (control / 'phases.jsonl').open('a') as log:
                log.write(json.dumps(dict(phase=name, returncode=status, failure=failure,
                    started_unix=time.time() - (time.monotonic() - started), ended_unix=time.time(),
                    elapsed_seconds=time.monotonic() - started)) + '\n')
            results.commit()
        print(f'Modal validation phase ended: {name}; exit={status}', flush=True)
        if status:
            if name == 'proposer-check' and self_mode:
                check = control / 'proposer-check/check_workdir/check_result.json'
                if check.is_file():
                    result = json.loads(check.read_text())
                    if result.get('wrote_file_correctly') is False and 'write_paths' in result:
                        raise RuntimeError(f"Proposer Write check failed: expected {result['expected_file']!r} "
                                           f"with content 'ladder'; requested paths: {result['write_paths']!r}")
            raise subprocess.CalledProcessError(status, argv)

    try:
        actual = subprocess.check_output(['git', '-C', str(code), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != plan['runtime_revision']:
            raise RuntimeError(f'Image runtime mismatch: {actual}')
        for name, expected in plan['runtime_source_sha256'].items():
            if hashlib.sha256((code / name).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f'Image source mismatch: {name}')
        shutil.copy2(root / 'cpu-ready.json', control / 'cpu-ready.json')
        cpu = json.loads((root / 'cpu-ready.json').read_text())
        if (cpu.get('cpu_installation_passed') is not True
                or cpu.get('revision') != actual
                or cpu.get('data_fingerprint') != env['CHESS_DATA_FINGERPRINT']):
            raise RuntimeError('Baked CPU audit does not match the requested runtime/data')
        # These paths otherwise live on ephemeral image storage. Preserve all
        # generated candidates and preflight configs, including failure evidence.
        for original, target in [
            (root / 'WHALE/domains/chess_puzzles/meta_harness/runs', out / 'harness-runs'),
            (root / 'preflight', out / 'preflight')]:
            if target.exists():
                # Resume: the volume already holds earlier attempts' records, which
                # saved paths reference. Keep the fresh image's copy beside them.
                if original.exists():
                    shutil.move(str(original), str(target / f'.image-attempt{attempt}'))
            elif original.exists():
                shutil.move(str(original), str(target))
            else:
                target.mkdir()
            original.symlink_to(target, target_is_directory=True)
        probe = str(control / 'modal_gpu_probe.py')
        command('host', [python, probe, '--output', str(control / 'host.json')])
        host = json.loads((control / 'host.json').read_text())
        env.update(CUDA_VISIBLE_DEVICES=host['ladder_job_gpus'], LADDER_JOB_GPUS=host['ladder_job_gpus'])
        command('logging-ready', [python, str(code / 'tools/observe_run.py'), str(out), '--once'])
        live = json.loads((control / 'live.json').read_text())
        if live.get('observation_error') or live.get('gpu_observation_error'):
            raise RuntimeError(f'Live logging did not initialize: {live}')
        with (control / 'observer.log').open('x') as log:
            observer = subprocess.Popen([python, str(code / 'tools/observe_run.py'), str(out)],
                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=code)
        command('nccl', [python, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2', probe, '--nccl'])
        command('kernels', ['bash', str(code / 'setup/install_gpu_kernels.sh')])
        command('preflight', ['bash', str(code / 'setup/preflight.sh'), plan['arm'], plan['profile']])
        if plan['arm'] == 'whale_deepseek' or (self_mode and not (out / 'self-proposer-verified.json').exists()):
            # One real proposer session from this container: egress, key and
            # tool calls through LiteLLM, before any training starts.
            command('proposer-check', ['bash', str(code / 'ladder/proposer_check.sh'), plan['arm']])
            if self_mode:
                publish(out / 'self-proposer-verified.json',
                        json.loads((control / 'proposer-check/check_workdir/check_result.json').read_text()))
                results.commit()
        state = out / 'cycles' / f"whale_self-{plan['profile']}-s42"
        if self_mode == 'compare':
            command('comparison', ['bash', '-ec',
                'source "$LADDER_HOME/ladder/arm_env.sh"; exec python "$LADDER_HOME/tools/checkpoint_comparison.py" "$1" "$2"',
                'compare', str(state), str(out / 'checkpoint-comparison')])
        else:
            if self_mode:
                env['LADDER_COMMIT_REQUEST'] = str(commit_request)
            command('cycles', ['bash', str(code / 'ladder/run_cycles.sh'), plan['arm'], plan['profile']])
        if self_mode == 'pilot':
            train = json.loads((state / 'c1-train/passed.json').read_text())
            search = json.loads((state / 'whale_self-c1-search/passed.json').read_text())
            metrics = train['metrics']['1']
            if not (train['passed'] and search['passed'] and metrics['online_rsft/total'] == 2048
                    and metrics['actor/sft_updates'] > 0 and search['candidates_requested'] == 6
                    and search['candidates_evaluated'] + search['candidates_rejected'] == 6
                    and search['solver_weight_digest']
                    and search['proposer_weight_digest'] == search['solver_weight_digest']
                    and (state / 'c1-accepted.py').is_file()):
                raise RuntimeError('Cycle 1 did not pass the matched self-proposer audit')
            write('status.json', dict(phase='cycle 1 saved', state='paused', ended_unix=time.time()))
            publish(out / 'self-pilot-passed.json', dict(
                cycle=1, revision=actual, trained_solver_digest=search['solver_weight_digest'],
                rollouts=2048, correct=metrics['online_rsft/accepted'], updates=metrics['actor/sft_updates'],
                candidate_slots=6, evaluated=search['candidates_evaluated'],
                rejected=search['candidates_rejected'], elapsed_minutes=round((time.monotonic()-began)/60, 1)))
        else:
            write('execution-completed.json', dict(execution_completed=True, raw_audit_required=True,
                                                 elapsed_seconds=time.monotonic() - began))
            write('status.json', dict(phase='completed', state='completed', ended_unix=time.time()))
    except BaseException as exc:
        write('status.json', dict(phase=phase, state='failed', ended_unix=time.time()))
        write('failure.json', dict(phase=phase, type=type(exc).__name__, message=str(exc),
                                  traceback=traceback.format_exc(), elapsed_seconds=time.monotonic() - began))
        raise
    finally:
        if observer is not None and observer.poll() is None:
            observer.terminate()
            try:
                observer.wait(timeout=15)
            except subprocess.TimeoutExpired:
                observer.kill()
                observer.wait(timeout=5)
        # Normal failure/deadline cleanup is provided by the existing controller.
        # Single-use container termination also releases any surviving children.
        for name in ('pip-freeze.txt', 'install.log'):
            if (root / name).exists():
                shutil.copy2(root / name, control / name)
        write('runtime.json', dict(elapsed_seconds=time.monotonic() - began))
        results.commit()
    return dict(results_volume=plan['results_volume'], execution_completed=self_mode != 'pilot', raw_audit_required=True)


def check_previous_attempt(results, entries, prior, plan):
    if prior['attempt'] >= plan['attempt']:
        raise ValueError('Attempt number conflicts with the saved experiment')
    if prior['runtime_revision'] == plan['runtime_revision']:
        return
    # A corrected smoke check can use a new image before any scientific work.
    # Old attempts stay on this Volume and still count toward the local budget.
    if (prior.get('self_mode') == plan['self_mode'] == 'pilot'
            and not entries.intersection({'cycles', 'self-proposer-verified.json', 'self-pilot-passed.json'})
            and all(prior[key] == plan[key] for key in ('trial', 'arm', 'profile', 'schedule', 'model_volume_id'))):
        try:
            status = json.loads(b''.join(results.read_file('/modal-control/status.json')))
        except FileNotFoundError:
            status = {}
        if status.get('state') == 'failed' and status.get('phase') == 'proposer-check':
            return
    raise ValueError('Prepared revision conflicts with the saved experiment')


def launch(plan, sources, receipt):
    import modal

    receipt.parent.mkdir(parents=True, exist_ok=True)
    # Persist the unique App ID before spawning a billable input.
    attempt = plan.get('attempt', 0)
    models = modal.Volume.from_name(plan['models_volume'])
    if plan.get('model_volume_id'):
        models.hydrate()
        if models.object_id != plan['model_volume_id']:
            raise ValueError('Model Volume differs from CPU preparation. Check your Modal workspace and environment.')
    results = modal.Volume.from_name(plan['results_volume'], create_if_missing=not attempt, version=2)
    if plan.get('results_volume_id'):
        results.hydrate()
        if results.object_id != plan['results_volume_id']:
            raise ValueError('Results Volume differs from the CPU write probe. Check workspace and environment.')
    entries = {Path(e.path).name for e in results.listdir('/')}
    if not attempt and entries:
        raise ValueError('Results Volume is not empty; inspect the previous invocation, then resume '
                         'with --attempt N or use a new --trial')
    if (attempt and plan.get('self_mode') and 'modal-control' not in entries
            and (not entries or any(name.startswith('modal-control-attempt') for name in entries))):
        plan['start_without_state'] = True
    elif attempt and 'modal-control' not in entries:
        raise ValueError('Resume needs the earlier attempt\'s results Volume')
    if plan.get('self_mode'):
        if 'modal-control' in entries:
            prior = json.loads(b''.join(results.read_file('/modal-control/plan.json')))
            check_previous_attempt(results, entries, prior, plan)
        ready = 'self-pilot-passed.json' in entries
        if ready and plan['self_mode'] == 'pilot':
            raise ValueError('Pilot already passed; use resume')
        if not ready and plan['self_mode'] != 'pilot':
            raise ValueError('Complete the pilot first')
        state = f"/cycles/whale_self-{plan['profile']}-s42"
        if ready:
            done = 'passed.json' in {Path(e.path).name for e in results.listdir(state)}
            if done != (plan['self_mode'] == 'compare'):
                raise ValueError('Main run already passed; export its report' if done else 'Finish the main run before compare')
            if done and 'checkpoint-comparison' in entries:
                if 'passed.json' in {Path(e.path).name for e in results.listdir('/checkpoint-comparison')}:
                    raise ValueError('Checkpoint comparison already passed; export the report')
    secrets = [modal.Secret.from_name(plan['api_secret'])] if plan.get('api_secret') else []
    app = modal.App('whale-ladder-gpu-' + plan['trial'] + (f'-a{attempt}' if attempt else ''))
    function = app.function(image=modal.Image.from_id(plan['image_id']), serialized=True,
        include_source=False, volumes={plan['mount']: results, '/models': models},
        secrets=secrets, **plan['resources'])(run_gpu)
    from run_state import write_json
    with modal.enable_output(), app.run(detach=True):
        with receipt.open('x') as f:
            json.dump(dict(state='submitting', app_id=app.app_id, plan=plan), f)
        if plan.get('self_mode'):
            claims = modal.Dict.from_name('whale-ladder-self-attempts', create_if_missing=True)
            key = (plan['trial'], attempt)
            if not claims.put(key, dict(app_id=app.app_id, plan=plan), skip_if_exists=True):
                winner = claims[key]
                write_json(receipt, dict(state='submitted-elsewhere', **winner))
                raise RuntimeError('This attempt was already submitted. Check the recorded App before resuming.')
        call = function.spawn(plan, sources, results)
        record = dict(state='submitted', app_id=app.app_id, function_call_id=call.object_id, plan=plan)
        write_json(receipt, record)
        print(json.dumps(record, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', required=True)
    parser.add_argument('--launch', action='store_true', help='Spend credits on this single GPU invocation')
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--cpu-receipt', type=Path, help='Use your own successful Modal CPU preparation receipt')
    parser.add_argument('--arm', default='whale_qwen4b', choices=ARMS)
    parser.add_argument('--profile', default='modal-smoke', help='A ladder/profiles/<name>.env')
    parser.add_argument('--hours', type=float, help='Function timeout in hours (default 3.83, max 24)')
    parser.add_argument('--attempt', type=int, default=0,
                        help='0 = fresh volume; N = resume attempt N on the same --trial volume')
    parser.add_argument('--self-mode', choices=('pilot', 'resume', 'compare'))
    args = parser.parse_args()
    plan, sources = prepare_plan(args.trial, args.cpu_receipt, args.arm, args.profile, args.hours, args.attempt)
    if args.self_mode:
        if (args.arm, args.profile) != ('whale_self', 'stampede3-self-matched') or not args.cpu_receipt:
            parser.error('Use your CPU receipt and the matched whale_self profile')
        plan['self_mode'] = args.self_mode
    if args.launch:
        if args.receipt is None:
            parser.error('--launch requires --receipt')
        launch(plan, sources, args.receipt)
    else:
        print(json.dumps(plan, indent=2))
