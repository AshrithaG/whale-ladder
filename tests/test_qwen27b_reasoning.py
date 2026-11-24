"""Resolved effort and the live-proxy Write gate, without model dependencies."""
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from qwen27b_reasoning import reasoning_effort, medium_write_gate


class ReasoningTests(unittest.TestCase):
    def test_default_medium_and_invalid_effort(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(reasoning_effort(), 'xhigh')
        with patch.dict(os.environ, QWEN27B_REASONING_EFFORT='medium'):
            self.assertEqual(reasoning_effort(), 'medium')
        with patch.dict(os.environ, QWEN27B_REASONING_EFFORT='high'):
            with self.assertRaisesRegex(ValueError, 'unset or medium'):
                reasoning_effort()

    def gate_fixture(self, root, wrapper):
        config = root / 'litellm.json'
        config.write_text(json.dumps(dict(model_list=[dict(model_name=name,litellm_params=dict(
            additional_drop_params=['reasoning_effort'],extra_body=dict(chat_template_kwargs=dict(reasoning_effort='medium'))))
            for name in ('ladder-proposer','*')])))
        env = dict(LADDER_MEDIUM_WRITE_GATE='1', LADDER_RUNG='qwen27b', QWEN27B_REASONING_EFFORT='medium',
                   LADDER_MEDIUM_WRITE_GATE_RECEIPT=str(root / 'gate.json'))
        return config, env

    def test_write_gate_records_actual_unique_output_and_runs_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def run(**kwargs):
                filename = re.search(r'create (medium-check-\w+\.txt)', kwargs['prompt'])[1]
                nonce = re.search(r'\n(ladder-medium-\w+)\n', kwargs['prompt'])[1]
                Path(kwargs['cwd'], filename).write_text(nonce)
                return SimpleNamespace(exit_code=0,tool_calls=[SimpleNamespace(name='Write',is_error=False)],
                                       command=['claude','-p',kwargs['prompt']])
            wrapper = SimpleNamespace(run=Mock(side_effect=run))
            config, env = self.gate_fixture(root, wrapper)
            with patch.dict(os.environ,env),patch.dict(sys.modules,meta_harness=SimpleNamespace(claude_wrapper=wrapper)):
                medium_write_gate(root, config)
                medium_write_gate(root / 'another-engine', config)
            wrapper.run.assert_called_once()
            receipt = json.loads((root / 'gate.json').read_text())
            self.assertTrue(receipt['passed'])
            self.assertEqual(receipt['reasoning_effort'],'medium')
            self.assertEqual(receipt['tool_calls'],['Write'])
            self.assertEqual(receipt['tool_errors'],0)
            self.assertEqual(Path(receipt['output_path']).read_text(),receipt['expected_text'])
            self.assertEqual(len(receipt['proxy_config_sha256']),64)

    def test_failed_write_gate_records_failure_and_blocks_search(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wrapper = SimpleNamespace(run=Mock(return_value=SimpleNamespace(exit_code=1,tool_calls=[],command=['claude'])))
            config, env = self.gate_fixture(root, wrapper)
            with patch.dict(os.environ,env),patch.dict(sys.modules,meta_harness=SimpleNamespace(claude_wrapper=wrapper)):
                with self.assertRaisesRegex(RuntimeError,'Write gate failed'):
                    medium_write_gate(root, config)
            self.assertFalse(json.loads((root / 'gate.json').read_text())['passed'])

    def test_gate_rejects_config_without_medium_before_claude(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wrapper = SimpleNamespace(run=Mock())
            config, env = self.gate_fixture(root, wrapper)
            config.write_text('{"model_list":[]}')
            with patch.dict(os.environ,env):
                with self.assertRaisesRegex(ValueError,'configuration'):
                    medium_write_gate(root, config)
            wrapper.run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
