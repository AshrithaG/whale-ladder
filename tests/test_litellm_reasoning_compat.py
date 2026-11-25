"""The 27B compatibility exception is shared by both proxy routes only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

SCRIPT=Path(__file__).resolve().parents[1]/'tools/make_litellm_config.py'


class ReasoningCompatibilityTests(unittest.TestCase):
    def config(self, rung, backend='local', **extra):
        env={key:value for key,value in os.environ.items() if not key.startswith(('LADDER_', 'PROPOSER_', 'LITELLM_', 'DEEPSEEK_', 'FIREWORKS_', 'QWEN27B_', 'SAIL_'))}
        env.update(LADDER_RUNG=rung,PROPOSER_BACKEND=backend,PROPOSER_PORT='30002',LITELLM_MASTER_KEY='fixture-key',**extra)
        return json.loads(subprocess.check_output([sys.executable,str(SCRIPT)],env=env,text=True))

    def test_qwen27b_named_and_wildcard_routes_preserve_model_default(self):
        config=self.config('qwen27b')
        self.assertEqual([row['model_name'] for row in config['model_list']],['ladder-proposer','*'])
        for route in config['model_list']:
            params=route['litellm_params']
            self.assertEqual(params,dict(model='hosted_vllm/proposer',api_base='http://127.0.0.1:30002/v1',
                api_key='EMPTY',additional_drop_params=['reasoning_effort']))
            self.assertNotIn('max_tokens',params)
            self.assertNotIn('reasoning_effort',params)
        self.assertEqual(config['litellm_settings'],dict(drop_params=True,num_retries=3,request_timeout=900))

    def test_medium_reaches_both_routes_without_changing_token_or_tool_controls(self):
        config=self.config('qwen27b',QWEN27B_REASONING_EFFORT='medium')
        for route in config['model_list']:
            params=route['litellm_params']
            self.assertEqual(params['extra_body'],{'chat_template_kwargs':{'reasoning_effort':'medium'}})
            self.assertEqual(params['additional_drop_params'],['reasoning_effort'])
            self.assertNotIn('reasoning_effort',params)
            self.assertNotIn('max_tokens',params)
            self.assertNotIn('tools',params)
        for route in self.config('qwen4b',QWEN27B_REASONING_EFFORT='medium')['model_list']:
            self.assertNotIn('extra_body',route['litellm_params'])

    def test_other_local_arms_keep_existing_parameter_handling(self):
        for rung in ('qwen4b','self',''):
            for route in self.config(rung)['model_list']:
                self.assertEqual(route['litellm_params'],dict(model='hosted_vllm/proposer',
                    api_base='http://127.0.0.1:30002/v1',api_key='EMPTY'))

    def test_api_rungs_unchanged_even_if_local_rung_label_is_present(self):
        config=self.config('qwen27b','api',DEEPSEEK_PROVIDER='deepseek',DEEPSEEK_MODEL='fixture-deepseek')
        for route in config['model_list']:
            self.assertEqual(route['litellm_params'],dict(model='deepseek/fixture-deepseek',api_key='os.environ/DEEPSEEK_API_KEY'))

    def test_sail_routes_through_openai_provider_with_explicit_base(self):
        config=self.config('deepseek','api',DEEPSEEK_PROVIDER='sail',
            SAIL_DEEPSEEK_MODEL='deepseek-ai/DeepSeek-V4.1-Flash-1017',SAIL_API_BASE='https://api.sailresearch.com/v1')
        self.assertEqual([row['model_name'] for row in config['model_list']],['ladder-proposer','*'])
        for route in config['model_list']:
            self.assertEqual(route['litellm_params'],dict(model='openai/deepseek-ai/DeepSeek-V4.1-Flash-1017',
                api_base='https://api.sailresearch.com/v1',api_key='os.environ/SAIL_API_KEY',
                additional_drop_params=['max_tokens'],extra_body={'service_tier':'asap'}))
        self.assertEqual(config['litellm_settings'],dict(drop_params=True,num_retries=3,request_timeout=900))
        self.assertNotIn('SAIL_API_KEY',json.dumps(config).replace('os.environ/SAIL_API_KEY',''))

    def test_sail_tier_is_explicit_and_flex_is_refused(self):
        env=dict(DEEPSEEK_PROVIDER='sail',SAIL_DEEPSEEK_MODEL='m',SAIL_API_BASE='https://example.invalid/v1')
        for route in self.config('deepseek','api',SAIL_SERVICE_TIER='balanced',**env)['model_list']:
            self.assertEqual(route['litellm_params']['extra_body'],{'service_tier':'balanced'})
        with self.assertRaises(subprocess.CalledProcessError):
            self.config('deepseek','api',SAIL_SERVICE_TIER='flex',**env)
        with self.assertRaises(subprocess.CalledProcessError):
            self.config('deepseek','api',DEEPSEEK_PROVIDER='sail',SAIL_API_BASE='https://example.invalid/v1')


if __name__=='__main__':
    unittest.main()
