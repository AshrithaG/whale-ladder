"""Operate the matched WHALE self run from one Mac. Cloud actions are explicit."""
import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from modal_gpu import HOURLY_ESTIMATE_USD, RESOURCES, profile_schedule

REPO = Path(__file__).resolve().parents[1]
LOCAL = REPO / '.candidate-control/modal-self'
TRIAL = 'yubo-whale-self-s42'
PROFILE = 'stampede3-self-matched'
VOLUME = f'whale-ladder-gpu-{TRIAL}'
STATE = f'/cycles/whale_self-{PROFILE}-s42'
CPU = LOCAL / 'cpu.json'
LIMIT = 11 * 3600
MODAL = [sys.executable, '-m', 'modal']


def child(script, *args):
    subprocess.run([sys.executable, str(REPO / 'tools' / script), *map(str, args)], cwd=REPO, check=True)


def records():
    return [json.loads(path.read_text()) for path in sorted(LOCAL.glob('attempt-*.json'))]


def app_state(app_id):
    data = subprocess.check_output([*MODAL, 'app', 'info', app_id, '--json'], text=True)
    return json.loads(data)['lifecycle']['state']


def read(volume, path):
    return json.loads(b''.join(volume.read_file(path)))


def budget_used(volume, history):
    """Charge the full reservation for any attempt without matching final telemetry."""
    directories = {Path(entry.path).name for entry in volume.listdir('/')} if history else set()
    measured = {}
    for directory in directories:
        if directory == 'modal-control' or directory.startswith('modal-control-attempt'):
            names = {Path(entry.path).name for entry in volume.listdir('/' + directory)}
            if {'plan.json', 'runtime.json'} <= names:
                plan = read(volume, f'/{directory}/plan.json')
                runtime = read(volume, f'/{directory}/runtime.json')['elapsed_seconds']
                if math.isfinite(runtime) and runtime > 0:
                    measured[plan['attempt']] = math.ceil(runtime)
    used = 0
    for record in history:
        plan = record['plan']
        timeout = plan['resources']['timeout']
        used += plan['resources']['startup_timeout'] + min(timeout, measured.get(plan['attempt'], timeout))
    return used


def submit(mode, hours, volume):
    if not CPU.is_file():
        raise ValueError('Run prepare in this workspace first')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    if json.loads(CPU.read_text())['source_revision'] != revision:
        raise ValueError('The prepared image is for another commit. Check the revision before resuming.')
    with (LOCAL / 'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history = records()
        if history and app_state(history[-1]['app_id']) != 'stopped':
            raise ValueError('Previous App has not stopped. Use status, logs, or stop.')
        if not history and mode != 'pilot':
            raise ValueError('Start with pilot')
        used = budget_used(volume, history)
        requested = int(hours * 3600) if math.isfinite(hours) else 0
        available = max(0, LIMIT - used - RESOURCES['startup_timeout'])
        if requested < 3600 or (mode == 'pilot' and requested > 7200) or requested > available:
            raise ValueError(f'Request exceeds limits. Available after startup reserve {available/3600:.2f}h; pilot maximum 2h, minimum request 1h.')
        attempt = len(history)
        planned = (requested + RESOURCES['startup_timeout']) / 3600
        print(f'Attempt {attempt}: up to {hours:g}h execution plus 10 min startup reserve '
              f'(~${planned*HOURLY_ESTIMATE_USD:.2f} compute in total).', flush=True)
        child('modal_gpu.py', '--arm', 'whale_self', '--profile', PROFILE, '--trial', TRIAL,
              '--self-mode', mode, '--cpu-receipt', CPU, '--attempt', attempt, '--hours', hours,
              '--receipt', LOCAL / f'attempt-{attempt:03d}.json', '--launch')


def export(volume):
    """Download only small completed records. Plot locally after releasing GPUs."""
    import stampede3_report as report
    if 'cycles' not in {Path(e.path).name for e in volume.listdir('/')}:
        raise ValueError('No experiment state yet; check status and logs')
    names = {Path(e.path).name for e in volume.listdir(STATE)}
    destination = LOCAL / 'reports'
    if 'passed.json' in names and read(volume, STATE + '/passed.json').get('passed') is True:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            required = ['passed.json', 'results.json', 'cycle-plan.json', 'timing-report.json', 'final-harness.py']
            for name in required + sorted(n for n in names if n.startswith('provenance-') and n.endswith('.json')):
                (state / name).write_bytes(b''.join(volume.read_file(f'{STATE}/{name}')))
            comparison = state / 'checkpoint-comparison'
            if 'checkpoint-comparison' in {Path(e.path).name for e in volume.listdir('/')}:
                files = {Path(e.path).name for e in volume.listdir('/checkpoint-comparison')}
                if 'passed.json' in files:
                    comparison.mkdir()
                    for name in ['results.json', 'passed.json']:
                        (comparison / name).write_bytes(b''.join(volume.read_file('/checkpoint-comparison/' + name)))
            report.export(state, comparison, destination, None)
        return
    rows = []
    for cycle in range(1, 11):
        train = f'c{cycle}-train'
        if train not in names or 'passed.json' not in {Path(e.path).name for e in volume.listdir(f'{STATE}/{train}')}:
            break
        receipt = read(volume, f'{STATE}/{train}/passed.json')
        if receipt.get('passed') is not True:
            break
        step = receipt['metrics'][str(cycle)]
        correct, total = step['online_rsft/accepted'], step['online_rsft/total']
        rows.append((cycle, correct, total, correct/total))
    if not rows:
        raise ValueError('No verified training phase to export yet')
    partial = destination / 'partial'
    partial.mkdir(parents=True, exist_ok=True)
    with (partial / 'training-only.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['cycle', 'correct', 'attempts', 'training_solve_rate'])
        writer.writerows(rows)
    report.plot(partial, rows, None, None)
    print(f'Partial training curve and CSV: {partial}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('plan', 'prepare', 'refresh', 'pilot', 'status', 'watch', 'logs', 'stop', 'export'):
        sub.add_parser(action)
    for action in ('resume', 'compare'):
        sub.add_parser(action).add_argument('--hours', type=float, required=True)
    sub.add_parser('backup').add_argument('destination', type=Path)
    checkpoint = sub.add_parser('checkpoint')
    checkpoint.add_argument('cycle', type=int, choices=range(1, 11))
    checkpoint.add_argument('destination', type=Path)
    args = parser.parse_args()
    action = args.action
    LOCAL.mkdir(parents=True, exist_ok=True)
    if action == 'plan':
        print(json.dumps(profile_schedule(REPO, PROFILE), indent=2))
        print(f'whale_self, seed 42, two H100s, pilot up to 2h; cumulative execution limit 11h (~${11*HOURLY_ESTIMATE_USD:.2f}).')
        return
    if action in ('prepare', 'refresh'):
        with (LOCAL / 'submit.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if CPU.is_file():
                child('modal_gpu_image.py', '--output', CPU, '--self-results-volume', VOLUME)
            elif action == 'refresh':
                raise ValueError('No saved CPU receipt to refresh. Check the checkout and workspace.')
            else:
                child('modal_candidate.py', '--fingerprint', '91c2fe70efad772c', '--output', CPU)
        return
    import modal
    volume = modal.Volume.from_name(VOLUME)
    if action in ('pilot', 'resume', 'compare'):
        submit(action, getattr(args, 'hours', 2), volume)
        return
    if action == 'export':
        export(volume)
        return
    if action in ('backup', 'checkpoint'):
        remote = '/'
        if action == 'checkpoint':
            phase = f'{STATE}/c{args.cycle}-train'
            if read(volume, phase + '/passed.json').get('passed') is not True:
                raise ValueError('This training phase has not completed')
            remote = f'{phase}/checkpoints/{Path(STATE).name}/global_step_{args.cycle}'
            files = {Path(e.path).name for e in volume.listdir(remote)}
            if not {'actor', 'data.pt'} <= files:
                raise ValueError('Checkpoint is incomplete')
        if args.destination.exists():
            raise ValueError('Choose a new destination directory for this download')
        args.destination.mkdir(parents=True)
        subprocess.run([*MODAL, 'volume', 'get', VOLUME, remote, str(args.destination)], check=True)
        return
    history = records()
    if not history:
        raise ValueError('No submitted GPU attempt in this checkout')
    app = history[-1]['app_id']
    if action == 'stop':
        lifecycle = app_state(app)
        if lifecycle != 'stopped':
            subprocess.run([*MODAL, 'app', 'stop', app, '--yes'], check=True)
            lifecycle = app_state(app)
        print(f'{app}: {lifecycle}')
        return
    if action == 'logs':
        options = ['--follow'] if app_state(app) != 'stopped' else []
        subprocess.run([*MODAL, 'app', 'logs', app, *options], check=True)
        return
    from modal_gpu_status import describe, load_snapshot
    while True:
        lifecycle = app_state(app)
        print(f'{app}: {lifecycle}', flush=True)
        try:
            active = read(volume, '/modal-control/plan.json')
            if active['attempt'] == history[-1]['plan']['attempt']:
                stage = read(volume, '/modal-control/status.json')
                print(f"{stage['phase']} ({stage.get('state', 'running')})")
                live = load_snapshot(volume)
                live['phase'] = stage
                print(describe(live), flush=True)
            else:
                print('Waiting for this attempt to publish its progress.')
        except FileNotFoundError:
            print('No progress file yet. Use logs for startup output.')
        if lifecycle == 'stopped' or action != 'watch':
            if lifecycle == 'stopped':
                entries = {Path(e.path).name for e in volume.listdir('/')}
                if 'self-pilot-passed.json' in entries:
                    print('Verified first cycle:', json.dumps(read(volume, '/self-pilot-passed.json')))
                remaining = (LIMIT - budget_used(volume, history)) / 3600
                available = max(0, remaining - RESOURCES['startup_timeout']/3600)
                print(f'Remaining allowance: {remaining:.2f}h, next request up to {math.floor(available*100)/100:.2f}h after startup reserve. Check actual credits before resuming.')
            return
        time.sleep(15)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, BlockingIOError) as exc:
        raise SystemExit(str(exc))
    except KeyboardInterrupt:
        raise SystemExit(130)
