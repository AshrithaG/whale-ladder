"""CPU-only checks for the Sail-backed whale_deepseek arm: run-wide dollar cap,
recorded proposer identity, and the Modal plan's schedule. No provider calls."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import cycle_controller as controller
import modal_gpu


class RunWideBudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)

    def ledger(self, name, *costs):
        directory = self.state / name
        directory.mkdir()
        (directory / 'proposer_cost.jsonl').write_text(
            ''.join(json.dumps(dict(cost_usd=c)) + '\n' for c in costs) + 'not json\n')

    def test_spend_sums_every_cycle_retry_and_set_aside_attempt(self):
        self.ledger('whale_deepseek-c1-search', 1.5, 2.0)
        self.ledger('whale_deepseek-c2-search.unfinished-123', 4.0)   # interrupted, then resumed
        self.ledger('whale_deepseek-c2-search', 0.5)
        self.ledger('whale_qwen4b-c1-search', 100.0)                   # another arm: not counted
        self.assertAlmostEqual(controller.proposer_spent(self.state, 'whale_deepseek'), 8.0)
        with patch.dict(os.environ, {'LADDER_MAX_USD': '25'}):
            controller.grant_search_budget(self.state, 'whale_deepseek', '25')
            self.assertAlmostEqual(float(os.environ['LADDER_MAX_USD']), 17.0)

    def test_exhausted_run_budget_stops_before_the_next_search(self):
        self.ledger('whale_deepseek-c1-search', 20.0, 5.0)
        with self.assertRaisesRegex(RuntimeError, 'budget spent across this run'):
            controller.grant_search_budget(self.state, 'whale_deepseek', '25')

    def test_no_cap_leaves_environment_alone(self):
        with patch.dict(os.environ, {}, clear=True):
            controller.grant_search_budget(self.state, 'whale_deepseek', '')
            self.assertNotIn('LADDER_MAX_USD', os.environ)


class IdentityTests(unittest.TestCase):
    def test_sail_identity_records_model_and_tier(self):
        env = dict(DEEPSEEK_PROVIDER='sail', SAIL_DEEPSEEK_MODEL='deepseek-ai/DeepSeek-V4.1-Flash-1017',
                   SAIL_SERVICE_TIER='asap', FIREWORKS_DEEPSEEK_MODEL='', DEEPSEEK_MODEL='deepseek-flash')
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(controller.proposer_identity('whale_deepseek'), dict(policy='api', provider='sail',
                model='deepseek-ai/DeepSeek-V4.1-Flash-1017', service_tier='asap'))

    def test_existing_providers_unchanged(self):
        with patch.dict(os.environ, dict(DEEPSEEK_PROVIDER='fireworks', FIREWORKS_DEEPSEEK_MODEL='f/m'), clear=True):
            self.assertEqual(controller.proposer_identity('whale_deepseek'),
                             dict(policy='api', provider='fireworks', model='f/m'))


class ProfileTests(unittest.TestCase):
    def test_matched_profile_schedule_is_the_spec(self):
        self.assertEqual(modal_gpu.profile_schedule(ROOT, 'deepseek-matched'), dict(
            cycles=10, training_steps_per_cycle=1, training_puzzles_per_step=256, training_attempts=8,
            search_iterations_per_cycle=2, candidate_slots_per_iteration=3, scoring_puzzles=256,
            scoring_attempts=1, final_test_puzzles=256, final_test_attempts=8))

    def test_smoke_profile_is_short_and_separate(self):
        schedule = modal_gpu.profile_schedule(ROOT, 'deepseek-smoke')
        self.assertEqual((schedule['cycles'], schedule['search_iterations_per_cycle']), (1, 2))

    def test_modal_smoke_schedule_unchanged(self):
        schedule = modal_gpu.profile_schedule(ROOT, 'modal-smoke')
        self.assertEqual((schedule['cycles'], schedule['training_steps_per_cycle'],
                          schedule['search_iterations_per_cycle']), (2, 1, 1))


if __name__ == '__main__':
    unittest.main()
