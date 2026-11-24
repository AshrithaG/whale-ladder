"""Pinned Qwen3.8 effort compatibility; an unset control retains model default."""
import os
import hashlib
import json
from pathlib import Path
import time
import uuid


def reasoning_effort():
    value = os.environ.get('QWEN27B_REASONING_EFFORT', '')
    if value not in ('', 'medium'):
        raise ValueError('QWEN27B_REASONING_EFFORT must be unset or medium')
    return value or 'xhigh'


def medium_write_gate(directory, proxy_config):
    if os.environ.get('LADDER_MEDIUM_WRITE_GATE', '0') != '1':
        return
    if os.environ.get('LADDER_RUNG') != 'qwen27b' or reasoning_effort() != 'medium':
        raise ValueError('Medium Write gate requires local qwen27b medium reasoning')
    config = json.loads(Path(proxy_config).read_text())
    routes = config['model_list']
    if {row['model_name'] for row in routes} != {'ladder-proposer', '*'} or any(
            row['litellm_params'].get('extra_body', {}).get('chat_template_kwargs', {}).get('reasoning_effort') != 'medium'
            or row['litellm_params'].get('additional_drop_params') != ['reasoning_effort'] for row in routes):
        raise ValueError('Live proxy configuration does not establish medium reasoning')
    receipt_path = Path(os.environ['LADDER_MEDIUM_WRITE_GATE_RECEIPT'])
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt.get('passed') is not True or receipt.get('reasoning_effort') != 'medium':
            raise ValueError('Existing medium Write gate did not pass')
        return
    from meta_harness import claude_wrapper
    work = Path(directory) / 'medium-write-gate-work'
    work.mkdir()
    nonce = 'ladder-medium-' + uuid.uuid4().hex
    filename = 'medium-check-' + uuid.uuid4().hex + '.txt'
    result = claude_wrapper.run(
        prompt=f'Use the Write tool to create {filename} in the current directory. Its entire content must be the following token without punctuation:\n{nonce}\nThen reply DONE.',
        model='ladder-proposer', allowed_tools=['Read', 'Write', 'Edit', 'Glob', 'Grep'],
        cwd=str(work), log_dir=str(work / 'claude_sessions'), name='medium-write-gate', timeout_seconds=900)
    target = work / filename
    tools = [call.name for call in result.tool_calls]
    errors = sum(bool(call.is_error) for call in result.tool_calls)
    passed = result.exit_code == 0 and 'Write' in tools and errors == 0 and target.is_file() and target.read_text().strip() == nonce
    receipt = dict(passed=passed, reasoning_effort='medium', exit_code=result.exit_code,
        tool_calls=tools, tool_errors=errors, command=result.command, output_path=str(target), expected_text=nonce,
        output_sha256=hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None,
        proxy_config_sha256=hashlib.sha256(Path(proxy_config).read_bytes()).hexdigest(), ended_unix=time.time())
    temporary = receipt_path.with_name(receipt_path.name + '.tmp')
    temporary.write_text(json.dumps(receipt, indent=2) + '\n')
    temporary.replace(receipt_path)
    if not passed:
        raise RuntimeError('Live medium Write gate failed')
