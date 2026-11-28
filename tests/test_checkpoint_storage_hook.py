"""Execute the optional storage hook and the completed/dirty-attempt guards."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
SOURCE=(ROOT/'ladder/hybrid_test.sh').read_text()
BLOCK='mkdir -p "$test_dir"\n'+SOURCE.split('if [[ "${LADDER_ROLLOUT_PROGRESS:-0}" == 1 ]]; then',1)[0].rsplit('mkdir -p "$test_dir"\n',1)[1]


class CheckpointHook(unittest.TestCase):
    def run_hook(self,helper=True,mode='train',dry='',existing=None,fail=False):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);directory=root/'train';directory.mkdir()
            if existing:(directory/existing).write_text('{"passed":true}' if existing=='passed.json' else '{}')
            marker=root/'called';script=root/'helper.py'
            script.write_text('import sys\nfrom pathlib import Path\nPath('+repr(str(marker))+').write_text("|".join(sys.argv[1:]))\nsys.exit('+str(7 if fail else 0)+')\n')
            env=dict(os.environ,PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH'],test_dir=str(directory),
                VERL_FILE_LOGGER_PATH=str(directory/'training-metrics.jsonl'),mode=mode,dry_run=dry,target_step='8',LADDER_HOME=str(ROOT))
            env.pop('LADDER_CHECKPOINT_STORAGE_HELPER',None)
            env.pop('LADDER_SFT_MICRO_PER_GPU',None)
            if helper:env['LADDER_CHECKPOINT_STORAGE_HELPER']=str(script)
            result=subprocess.run(['bash','-c','set -euo pipefail\n'+BLOCK],env=env,capture_output=True,text=True)
            return result.returncode,marker.read_text() if marker.exists() else None

    def test_default_behavior_never_invokes_helper(self):self.assertEqual(self.run_hook(helper=False),(0,None))
    def test_configured_training_executes_helper(self):
        code,arguments=self.run_hook();self.assertEqual(code,0);self.assertTrue(arguments.endswith('|train|8'))
    def test_helper_failure_propagates(self):self.assertEqual(self.run_hook(fail=True)[0],7)
    def test_completed_and_dirty_guards_precede_hook(self):
        self.assertEqual(self.run_hook(existing='passed.json'),(0,None))
        self.assertEqual(self.run_hook(existing='training-metrics.jsonl'),(2,None))
    def test_dry_run_and_eval_do_not_place_checkpoints(self):
        self.assertEqual(self.run_hook(dry='--dry-run'),(0,None));self.assertEqual(self.run_hook(mode='eval'),(0,None))


class MicrobatchHook(unittest.TestCase):
    def policy(self,value=None):
        block=SOURCE.split('export RSFT_SFT_EPOCHS=',1)[1].split('export TRAINER_SAVE_FREQ=',1)[0]
        env=dict(os.environ,num_gpus='2');env.pop('LADDER_SFT_MICRO_PER_GPU',None)
        if value is not None:env['LADDER_SFT_MICRO_PER_GPU']=value
        return subprocess.run(['bash','-c','set -euo pipefail\nexport RSFT_SFT_EPOCHS='+block+'\necho "$RSFT_SFT_MINI_BATCH_SIZE|$RSFT_SFT_MICRO_PER_GPU"'],env=env,capture_output=True,text=True)

    def test_historical_default_and_global_minibatch(self):
        self.assertEqual(self.policy().stdout.strip(),'32|1')
        self.assertEqual(self.policy('2').stdout.strip(),'32|2')
        self.assertEqual(self.policy('4').stdout.strip(),'32|4')

    def test_invalid_values_fail_closed(self):
        for value in ('0','3','8','02','04','','-1','4; true'):
            with self.subTest(value=value):self.assertEqual(self.policy(value).returncode,2)

    def test_selection_helper_is_opt_in_and_must_be_immutable(self):
        block=BLOCK.split('# An opted-in selection helper',1)[1].split('# Optional immutable',1)[0]
        run=lambda env:subprocess.run(['bash','-c','set -euo pipefail\n'+block.split('\n',1)[1]],env=env,capture_output=True).returncode
        env=dict(os.environ,mode='train',dry_run='',test_dir='/tmp/unused',target_step='3')
        env.pop('LADDER_SFT_SELECTION_HELPER',None)
        for value in ('2','4'):
            env['LADDER_SFT_MICRO_PER_GPU']=value
            self.assertEqual(run(env),0,'An explicit microbatch alone needs no helper')
        env['LADDER_SFT_SELECTION_HELPER']='/tmp/other-helper.py'
        self.assertEqual(run(env),2)
        for mode,dry in [('eval',''),('train','--dry-run')]:
            env.update(mode=mode,dry_run=dry)
            self.assertEqual(run(env),0)


if __name__=='__main__':unittest.main()
