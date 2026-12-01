"""Derive a CPU-verified runtime image from the saved installation, without reinstalling it.

The input is a clean local commit. Its Git bundle supplies the exact source;
no GitHub push or GPU allocation is needed to prepare this image.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import modal

BASE_IMAGE = 'im-1uRsQ0NES8BmdMyIrsoQSR'


def audit_runtime(revision, parent_revision=None):
    import json
    import os
    from pathlib import Path
    import shutil
    import subprocess

    root, code = Path('/opt/whale-work'), Path('/opt/whale-ladder')
    actual = subprocess.check_output(['git', '-C', str(code), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != revision:
        raise RuntimeError(f'Unexpected runtime: {actual}')
    if parent_revision:
        parent = json.loads((root / 'cpu-ready.json').read_text())
        if not parent.get('cpu_installation_passed') or parent['revision'] != parent_revision:
            raise ValueError('The base image does not contain the expected CPU installation')
    shutil.copy2(root / 'cpu-ready.json', root / 'parent-cpu-ready.json')
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    # vLLM's kernel-download CLI performs CUDA device detection. Keep the
    # existing installer in the GPU phase rather than faking a device on CPU.
    profile = 'stampede3-self-matched' if parent_revision else 'modal-smoke'
    if parent_revision:
        env.update(LADDER_ROOT=str(root), LADDER_HOME=str(code), LADDER_MODEL_CACHE='/models/hf',
                   LADDER_GCC_MODULE='', CHESS_DATA_FINGERPRINT=parent['data_fingerprint'],
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    subprocess.run(['bash', '-euc', '''
set -a
source /opt/whale-ladder/ladder/config.env
source "/opt/whale-ladder/ladder/profiles/$1.env"
source "$VENV/bin/activate"
if [[ "$1" == modal-smoke ]]; then
  python "$LADDER_HOME/setup/install_rollout_progress.py" "$WHALE_DIR/domains/chess_puzzles" "$LADDER_ROOT/logging-source-backups"
fi
python "$LADDER_HOME/setup/check_cpu_install.py" --fingerprint "$CHESS_DATA_FINGERPRINT" --output "$LADDER_ROOT/cpu-ready.json"
if [[ "$1" == modal-smoke ]]; then
  python "$LADDER_HOME/tools/observe_run.py" /tmp/logging-cpu-check --once
fi
''', 'audit-runtime', profile], env=env, check=True)


def read_receipt():
    import json
    from pathlib import Path
    root = Path('/opt/whale-work')
    return dict(audit=json.loads((root / 'cpu-ready.json').read_text()),
        parent_audit=json.loads((root / 'parent-cpu-ready.json').read_text()),
        instrumentation=json.loads((root / 'logging-source-backups/rollout-progress-install.json').read_text()))


def verify_self_mount(root='/opt/whale-work', code='/opt/whale-ladder', cache='/models/hf'):
    """Exercise a separate Node process on the same public mount as the GPU run."""
    from pathlib import Path
    import subprocess
    import sys
    import tempfile

    root = Path(root)
    sys.path.insert(0, str(Path(code) / 'tools'))
    from modal_candidate import read_receipt as check_weights
    audit = check_weights(root, cache)
    runs = root / 'runs'
    with tempfile.TemporaryDirectory(prefix='.write-probe-', dir=runs) as directory:
        work = Path(directory) / 'current'
        work.mkdir()
        target = work / 'check.txt'
        subprocess.run([str(root / 'venv/bin/node'), '-e',
                        "require('node:fs').writeFileSync(process.argv[1], 'ladder', {flag: 'wx'})",
                        str(target)], cwd=work, check=True, timeout=15)
        if target.read_bytes() != b'ladder':
            raise RuntimeError('Cannot read back the exact file on the results Volume')
        # The next GPU invocation archives the prior nonempty attempt directory.
        archived = work.rename(Path(directory) / 'archived')
        if (archived / 'check.txt').read_bytes() != b'ladder':
            raise RuntimeError('Cannot archive an attempt directory on the results Volume')
    return audit


def verify_reuse_inputs(home, parent, revision):
    if not parent.get('cpu_installation_passed') or parent['source_revision'] != parent['revision']:
        raise ValueError('A verified CPU image receipt is required for refresh')
    # All install scripts, copied dependencies, model/data pins and build recipe.
    inputs = ['setup', 'patches', 'shim', 'ladder/config.env', 'ladder/profiles',
              'tools/modal_candidate.py', 'tools/data_fingerprint.py']
    changed = subprocess.check_output(['git', 'diff', '--name-only', parent['revision'], revision, '--', *inputs],
                                      cwd=home, text=True).splitlines()
    if changed:
        raise ValueError('CPU installation inputs changed: ' + ', '.join(changed))


def prepare(output, base_image=BASE_IMAGE, results_volume=None):
    from run_state import write_json
    home = Path(__file__).resolve().parents[1]
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=home, text=True).strip():
        raise ValueError('Commit the runtime changes before preparing an image')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=home, text=True).strip()
    models = modal.Volume.from_name('whale-ladder-candidate-models')
    parent = None
    if results_volume:
        parent = json.loads(output.read_text())
        verify_reuse_inputs(home, parent, revision)
        models.hydrate()
        if models.object_id != parent['model_volume_id']:
            raise ValueError('Model Volume differs from the saved CPU preparation')
        first_submission = not any(output.parent.glob('attempt-*.json'))
        results = modal.Volume.from_name(results_volume, create_if_missing=first_submission, version=2)
        results.hydrate()
        if parent.get('write_probe_volume_id') and parent['write_probe_volume_id'] != results.object_id:
            raise ValueError('Results Volume differs from the previous CPU write probe')
        if parent['revision'] == revision and parent.get('write_probe_volume_id') == results.object_id:
            print(f"CPU refresh already passed: {parent['modal_image_id']}")
            return
        base_image = parent['modal_image_id']
        print(f"Reusing CPU image {base_image} and model Volume {models.object_id}", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        bundle = Path(directory) / 'runtime.bundle'
        subprocess.run(['git', 'bundle', 'create', str(bundle), 'HEAD'], cwd=home, check=True)
        image = (modal.Image.from_id(base_image)
            .add_local_file(bundle, '/tmp/whale-runtime.bundle', copy=True)
            .run_commands('git -C /opt/whale-ladder fetch /tmp/whale-runtime.bundle HEAD',
                          f'git -C /opt/whale-ladder checkout --detach {revision}')
            .run_function(audit_runtime, args=(revision, parent['revision'] if parent else None),
                          cpu=4, memory=8192, timeout=900,
                          volumes={'/models': models}, include_source=True))
        app = modal.App('whale-ladder-self-cpu-refresh' if parent else 'whale-ladder-logging-cpu')
        mounts = {'/models': models, '/opt/whale-work/runs': results} if parent else {}
        receipt = app.function(image=image, serialized=True, include_source=False, volumes=mounts,
                               cpu=1, memory=1024, timeout=60)(verify_self_mount if parent else read_receipt)
        with modal.enable_output(), app.run():
            result = receipt.remote()
            if parent:
                immutable = ('installed_packages', 'model', 'model_revision', 'model_weight_bytes',
                             'dataset_sha256', 'data_fingerprint', 'whale_revision', 'constraint_sha256')
                if result['revision'] != revision or any(result[k] != parent[k] for k in immutable):
                    raise ValueError('Refreshed CPU audit differs from the original environment, model or data')
                record = dict(result, base_image=parent['base_image'], model_volume=parent['model_volume'],
                              model_volume_id=models.object_id, write_probe_volume_id=results.object_id,
                              parent_runtime_revision=parent['revision'])
            else:
                record = dict(result['audit'], parent_runtime_revision=result['parent_audit']['revision'],
                    logging_instrumentation=result['instrumentation'],
                    note='Existing CPU installation reused; source updated and logging audited on CPU. Device-dependent kernel setup and GPU preflight remain required.')
            record.update(modal_image_id=image.object_id, source_revision=revision, parent_image_id=base_image,
                          gpu_requested=False, gpu_validated=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        if parent:
            write_json(output.with_name(f"cpu-{parent['modal_image_id']}.json"), parent)
        write_json(output, record)
        label = 'CPU refresh passed' if parent else 'CPU-verified logging image'
        print(f'{label}: {record["modal_image_id"]}; receipt: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-image', default=BASE_IMAGE, help='Your existing CPU-prepared image ID')
    parser.add_argument('--self-results-volume', help='Refresh the matched CPU receipt at --output and check this mount')
    args=parser.parse_args()
    prepare(args.output,args.base_image,args.self_results_volume)
