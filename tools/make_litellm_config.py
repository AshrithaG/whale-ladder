"""Print the LiteLLM proxy config for the current rung.

Claude Code speaks the Anthropic Messages API; LiteLLM translates it to the
backend's API. Every model name Claude Code asks for ("*") is routed to the one
proposer model of this rung, so background calls (titles, summaries) cannot
reach a different model than the one being tested.

Reads: LADDER_RUNG, PROPOSER_BACKEND, PROPOSER_PORT, LITELLM_MASTER_KEY,
DEEPSEEK_PROVIDER, FIREWORKS_DEEPSEEK_MODEL, DEEPSEEK_MODEL, SAIL_DEEPSEEK_MODEL,
SAIL_API_BASE, SAIL_SERVICE_TIER.
"""

from __future__ import annotations

import json
import os
import sys

from qwen27b_reasoning import reasoning_effort


def backend_params() -> dict:
    backend = os.environ["PROPOSER_BACKEND"]
    if backend == "local":
        params = {
            "model": "hosted_vllm/proposer",
            "api_base": f"http://127.0.0.1:{os.environ['PROPOSER_PORT']}/v1",
            "api_key": "EMPTY",
        }
        if os.environ.get("LADDER_RUNG") == "qwen27b":
            # Claude's thinking budget becomes OpenAI reasoning_effort="high",
            # which Qwen3.8 rejects. Omit that translated label so the pinned
            # model retains its default xhigh; token/tool budgets stay intact.
            params["additional_drop_params"] = ["reasoning_effort"]
            effort = reasoning_effort()
            if effort == "medium":
                params["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": effort}}
        return params
    provider = os.environ.get("DEEPSEEK_PROVIDER", "fireworks")
    if provider == "fireworks":
        model_id = os.environ.get("FIREWORKS_DEEPSEEK_MODEL", "").strip()
        if not model_id:
            sys.exit("FIREWORKS_DEEPSEEK_MODEL is not set (the model id shown on fireworks.ai/models)")
        return {"model": f"fireworks_ai/{model_id}", "api_key": "os.environ/FIREWORKS_API_KEY"}
    if provider == "deepseek":
        return {
            "model": f"deepseek/{os.environ.get('DEEPSEEK_MODEL', 'deepseek-flash')}",
            "api_key": "os.environ/DEEPSEEK_API_KEY",
        }
    if provider == "sail":
        # Sail is OpenAI-compatible. Its chat endpoint rejects the deprecated
        # max_tokens field, which LiteLLM forwards unchanged for openai/ models,
        # and accepts only the asap and balanced service tiers (flex is 400).
        model_id = os.environ.get("SAIL_DEEPSEEK_MODEL", "").strip()
        api_base = os.environ.get("SAIL_API_BASE", "").strip()
        tier = os.environ.get("SAIL_SERVICE_TIER", "asap").strip()
        if not model_id or not api_base:
            sys.exit("SAIL_DEEPSEEK_MODEL and SAIL_API_BASE must be set (docs.sailresearch.com/models)")
        if tier not in ("asap", "balanced"):
            sys.exit(f"SAIL_SERVICE_TIER={tier}: chat completions accept only asap or balanced")
        return {
            "model": f"openai/{model_id}",
            "api_base": api_base,
            "api_key": "os.environ/SAIL_API_KEY",
            "additional_drop_params": ["max_tokens"],
            "extra_body": {"service_tier": tier},
        }
    sys.exit(f"unknown DEEPSEEK_PROVIDER={provider}")


def main() -> None:
    params = backend_params()
    config = {
        "model_list": [
            {"model_name": "ladder-proposer", "litellm_params": params},
            {"model_name": "*", "litellm_params": params},
        ],
        # Claude Code sends Anthropic-only fields (e.g. cache_control, effort);
        # drop what the backend does not accept instead of failing the call.
        "litellm_settings": {"drop_params": True, "num_retries": 3, "request_timeout": 900},
        "general_settings": {"master_key": os.environ["LITELLM_MASTER_KEY"]},
    }
    # JSON is valid YAML, and avoids a PyYAML dependency.
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
