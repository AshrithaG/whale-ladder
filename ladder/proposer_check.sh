#!/usr/bin/env bash
# Check one proposer rung end to end in a few minutes, before spending GPU hours:
# serve the model (if local), start LiteLLM, and run one Claude Code session
# through WHALE's own claude_wrapper that must use the Write tool.
#
#   bash ladder/proposer_check.sh ARM      (whale_deepseek | whale_qwen27b | whale_qwen4b | whale_self)
#
# whale_self has no trained checkpoint yet, so it is checked with the base
# weights, i.e. exactly as whale_qwen4b.
set -euo pipefail

export ARM="${1:?usage: proposer_check.sh ARM}"
export PROFILE=check
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/arm_env.sh"
[[ -n "$PROPOSER_BACKEND" ]] || { ladder_log "ERROR: $ARM has no proposer"; exit 2; }
if [[ -n "${LADDER_CHECK_OUT:-}" ]]; then
  export RUN_OUT="$LADDER_CHECK_OUT" CLAUDE_CONFIG_DIR="$LADDER_CHECK_OUT/state/claude-config"
  export LADDER_COST_LEDGER="$RUN_OUT/proposer_cost.jsonl"
  mkdir -p "$RUN_OUT/logs" "$CLAUDE_CONFIG_DIR"
fi
trap 'stop_servers' EXIT

if [[ "$PROPOSER_BACKEND" == local ]]; then
  model="$PROPOSER_MODEL_PATH"
  [[ "$model" == "@checkpoint" ]] && model="$SOLVER_MODEL_PATH"
  # In the real run the proposer gets only its own GPUs; here it may use the
  # same number of GPUs, starting from GPU 0.
  gpus="$(seq -s, 0 $(( PROPOSER_TP - 1 )))"
  start_vllm proposer "$model" proposer "$gpus" "$PROPOSER_PORT" \
    "${PROPOSER_MAX_MODEL_LEN:-131072}" "$PROPOSER_TP" 1 \
    --enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER:-qwen3_coder}" \
    --reasoning-parser "${REASONING_PARSER:-qwen3}"
  wait_http "http://127.0.0.1:$PROPOSER_PORT/v1/models" 1800 proposer
fi

python "$LADDER_HOME/tools/make_litellm_config.py" > "$RUN_OUT/state/litellm.yaml"
start_bg litellm "$RUN_OUT/logs/litellm.log" \
  litellm --config "$RUN_OUT/state/litellm.yaml" --host 127.0.0.1 --port "$LITELLM_PORT"
wait_http "http://127.0.0.1:$LITELLM_PORT/health/liveliness" 300 litellm

work="$RUN_OUT/check_workdir"
rm -rf "$work"; mkdir -p "$work"
cd "$DOMAIN_DIR"
status=0
python "$LADDER_HOME/tools/check_proposer_write.py" "$work" || status=$?
if (( status == 0 )); then
  ladder_log "PASS: $ARM proposer path works (result in $work/check_result.json)"
else
  ladder_log "FAIL: $ARM proposer path; see $work/check_result.json and $RUN_OUT/logs/"
fi
exit "$status"
