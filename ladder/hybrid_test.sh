#!/usr/bin/env bash
# Two GPUs share generation and FSDP2 training. Isolated validation only.
#
# Defaults are the H100 run (2 GPUs, 256 puzzles x 8 attempts per step). Every
# size can be overridden from the environment, which ladder/profiles/ use for
# the 4090 mini run and the CPU mock run:
#   HYBRID_NUM_GPUS (2), HYBRID_TRAIN_BATCH (256), HYBRID_ROLLOUT_N (8),
#   HYBRID_VAL_PUZZLES (16), HYBRID_VAL_ROLLOUT_N (2), HYBRID_EVAL_PUZZLES (256),
#   HYBRID_EVAL_ATTEMPTS (8), HYBRID_ALLOW_ZERO_ACCEPTED (0),
#   LADDER_TRAIN_LAUNCHER (the prepared verl launcher), LADDER_ALLOW_NO_SLURM (0).
set -euo pipefail
test_dir="${1:?output directory required}"
mkdir -p "$test_dir"
test_dir="$(cd "$test_dir" && pwd)"
dry_run="${2:-}"
mode="${HYBRID_MODE:-train}"
training_steps="${HYBRID_TRAINING_STEPS:-2}"
[[ "$training_steps" =~ ^[1-9][0-9]?$ ]] || { echo 'HYBRID_TRAINING_STEPS must be 1-99' >&2; exit 2; }
start_step=0
if [[ "$mode" == train && -n "${HYBRID_RESUME_CHECKPOINT:-}" ]]; then
  [[ "$HYBRID_RESUME_CHECKPOINT" =~ /global_step_([0-9]+)$ ]] || { echo 'Invalid resume checkpoint path' >&2; exit 2; }
  start_step="${BASH_REMATCH[1]}"
  test -d "$HYBRID_RESUME_CHECKPOINT/actor"
  test -f "$HYBRID_RESUME_CHECKPOINT/data.pt"
fi
target_step=$((start_step+training_steps))
case "$mode" in train|eval) ;; *) echo 'HYBRID_MODE must be train or eval' >&2; exit 2 ;; esac
num_gpus="${HYBRID_NUM_GPUS:-2}"
# Training uses the baseline environment below. Retain the search backend only
# for checking resident-server receipts; it does not configure the trainer.
persistent_search_backend="${PROPOSER_BACKEND:-local}"
# Training is the same for every arm, so its environment is always rsft_only's.
export ARM=rsft_only PROFILE="${PROFILE:-smoke}" LADDER_NUM_GPUS="$num_gpus"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/arm_env.sh"
[[ -n "${SLURM_JOB_ID:-}" || "${LADDER_ALLOW_NO_SLURM:-0}" == 1 ]] || { echo 'Use an existing Slurm allocation' >&2; exit 2; }
job_tag="${SLURM_JOB_ID:-local$$}"
[[ "$(job_gpus "$(seq -s, 0 $((num_gpus - 1)))")" == "$LADDER_JOB_GPUS" ]] || { echo "Exactly $num_gpus assigned GPU(s) are required" >&2; exit 2; }
export RUN_NAME="${HYBRID_RUN_NAME:-hybrid-check-j$job_tag}"
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid hybrid run name' >&2; exit 2; }
export RUN_OUT="$test_dir" OUTPUT_ROOT="$test_dir/checkpoints"
export PROJECT_DIR="$DOMAIN_DIR"
export RAY_TMPDIR="/tmp/ray-${USER:-u}-${job_tag}-hy"
export N_GPUS_PER_NODE="$num_gpus" NNODES=1 ROLLOUT_GPUS_PER_NODE="$num_gpus" ROLLOUT_NNODES=1
export TRAIN_BATCH_SIZE="${HYBRID_TRAIN_BATCH:-256}" ROLLOUT_N="${HYBRID_ROLLOUT_N:-8}" VAL_ROLLOUT_N="${HYBRID_VAL_ROLLOUT_N:-2}"
export PPO_MINI_BATCH_SIZE="$TRAIN_BATCH_SIZE"
validation_puzzles="${HYBRID_VAL_PUZZLES:-16}"
if [[ "$mode" == eval ]]; then
  : "${HYBRID_SOURCE_CHECKPOINT:?evaluation requires a checkpoint}"
  validation_puzzles="${HYBRID_EVAL_PUZZLES:-256}"
  [[ "$HYBRID_SOURCE_CHECKPOINT" =~ /global_step_([0-9]+)$ ]] || { echo "Invalid evaluation checkpoint" >&2; exit 2; }
  export HYBRID_EVAL_STEP="${BASH_REMATCH[1]}"
  export VAL_ROLLOUT_N="${HYBRID_EVAL_ATTEMPTS:-8}"
fi
export CHESS_PUZZLE_ALGO=rsft ENABLE_ONLINE_RSFT=true
# update_sft_policy receives a shard and interprets this field per worker.
# Keep the global SFT minibatch at 64 across the data-parallel workers.
export RSFT_SFT_EPOCHS=1 RSFT_SFT_MINI_BATCH_SIZE=$((64 / num_gpus)) RSFT_SFT_MICRO_PER_GPU="${LADDER_SFT_MICRO_PER_GPU-1}"
case "$RSFT_SFT_MICRO_PER_GPU" in 1|2|4) ;; *) echo 'LADDER_SFT_MICRO_PER_GPU must be 1, 2 or 4' >&2; exit 2 ;; esac
export TRAINER_SAVE_FREQ=1 TRAINER_TEST_FREQ=1 TRAINER_TOTAL_EPOCHS=1 TRAINER_VAL_BEFORE_TRAIN=False
export FSDP_STRATEGY=fsdp2 FSDP_NATIVE_CPU_OFFLOAD=True
export FSDP_PARAM_OFFLOAD=False FSDP_OPTIM_OFFLOAD=False USE_KL_LOSS=False
export ENFORCE_EAGER=false GPU_MEM_UTIL="${HYBRID_GPU_MEM_UTIL:-0.75}" AGENT_NUM_WORKERS="${HYBRID_AGENT_NUM_WORKERS:-8}" REWARD_NUM_WORKERS=1
export TRAINER_LOGGER='[console,file]' TRAINER_LOGGER_IF_NO_WANDB='[console,file]'
export VERL_FILE_LOGGER_PATH="$test_dir/training-metrics.jsonl"
mkdir -p "$test_dir"
if PYTHONPATH="$LADDER_HOME/tools" python -c 'import sys; from run_state import phase_passed; sys.exit(not phase_passed(sys.argv[1]))' "$test_dir"; then
  echo 'Hybrid test already passed; preserving results.'
  exit 0
fi
if [[ -f "$VERL_FILE_LOGGER_PATH" && "$dry_run" != --dry-run ]]; then
  echo 'Use a fresh output directory for another hybrid attempt.' >&2
  exit 2
fi
# An opted-in selection helper must be the immutable one, and runs before every actual training cycle.
if [[ "$mode" == train && "$dry_run" != --dry-run && -n "${LADDER_SFT_SELECTION_HELPER:-}" ]]; then
  [[ "${LADDER_SFT_SELECTION_HELPER:-}" == /opt/whale-ops/microbatch.py ]] || { echo 'Immutable microbatch selection helper required' >&2; exit 2; }
  python "$LADDER_SFT_SELECTION_HELPER" cycle "$test_dir" "$target_step"
fi
# Optional immutable operations helper; completed/dirty attempts were guarded above.
if [[ "$mode" == train && "$dry_run" != --dry-run && -n "${LADDER_CHECKPOINT_STORAGE_HELPER:-}" ]]; then
  python "$LADDER_CHECKPOINT_STORAGE_HELPER" "$test_dir" "$mode" "$target_step"
fi
if [[ "${LADDER_ROLLOUT_PROGRESS:-0}" == 1 ]]; then
  python "$LADDER_HOME/setup/install_rollout_progress.py" "$DOMAIN_DIR" "$test_dir/source-backups"
fi
python "$LADDER_HOME/setup/prepare_hybrid_launcher.py" "$DOMAIN_DIR" "$test_dir/launcher"
export LADDER_HYBRID_PREAMBLE="$test_dir/launcher/preamble_hybrid.py"
launcher="${LADDER_TRAIN_LAUNCHER:-$test_dir/launcher/train_hybrid.sh}"
export VAL_FILES="$test_dir/validation-$validation_puzzles.parquet"
python - "$DOMAIN_DIR/data/chess_puzzle/lichess_puzzles_test_256.parquet" "$VAL_FILES" "$validation_puzzles" <<'PY'
import sys
import pyarrow.parquet as pq
pq.write_table(pq.read_table(sys.argv[1]).slice(0,int(sys.argv[3])),sys.argv[2])
PY
unset VAL_FILES_HYDRA TRAIN_FILES_HYDRA VAL_DATA_DIR ROLLOUT_DATA_DIR
args=(trainer.resume_mode=disable "trainer.total_training_steps=$target_step"
      trainer.use_legacy_worker_impl=enable
      actor_rollout_ref.rollout.checkpoint_engine.backend=naive
      actor_rollout_ref.rollout.free_cache_engine=True
      actor_rollout_ref.rollout.disable_log_stats=False
      "actor_rollout_ref.rollout.engine_kwargs.vllm.gdn_prefill_backend=${HYBRID_GDN_PREFILL_BACKEND:-triton}"
      actor_rollout_ref.rollout.tensor_model_parallel_size=1
      actor_rollout_ref.rollout.data_parallel_size=1
      actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
      '~trainer.disaggregated_rsft')
if [[ "${LADDER_ROLLOUT_PROGRESS:-0}" == 1 ]]; then
  args+=("+trainer.rollout_progress_dir=$test_dir/rollout-progress")
fi
if [[ "$mode" == train && -n "${HYBRID_RESUME_CHECKPOINT:-}" ]]; then
  args+=(trainer.resume_mode=resume_path "trainer.resume_from_path=$HYBRID_RESUME_CHECKPOINT")
fi
if [[ "$mode" == eval ]]; then
  args+=(trainer.resume_mode=resume_path "trainer.resume_from_path=$HYBRID_SOURCE_CHECKPOINT"
         trainer.val_only=True trainer.val_before_train=True)
fi
if [[ "$dry_run" == --dry-run ]]; then
  bash "$launcher" "${args[@]}" --cfg job > "$test_dir/composed-config.log" 2>&1
  echo 'Hybrid config composed; GPU execution is not yet validated.'
  exit 0
fi
cleanup() {
  if [[ "${LADDER_ROLLOUT_PROGRESS:-0}" == 1 ]]; then
    python "$LADDER_HOME/setup/ladder_rollout_progress.py" "$test_dir/rollout-progress" "$test_dir/rollout-progress-final.json" || true
  fi
  stop_job_ray
}
trap cleanup EXIT
if [[ -n "${HYBRID_PERSISTENT_SLEEP_RECEIPT:-}" ]]; then
  PROPOSER_BACKEND="$persistent_search_backend" python "$LADDER_HOME/tools/persistent_search.py" \
    --check-sleep-receipt "$HYBRID_PERSISTENT_SLEEP_RECEIPT"
else
  wait_gpus_free 120
fi
echo "HYBRID CHECK START: mode=$mode; $num_gpus GPU(s); memory=$GPU_MEM_UTIL; backend=${HYBRID_GDN_PREFILL_BACKEND:-triton}; $((TRAIN_BATCH_SIZE * ROLLOUT_N)) rollouts per full batch"
timeout --signal=TERM --kill-after=60s "${HYBRID_TIMEOUT_S:-5400}s" bash "$launcher" "${args[@]}" 2>&1 | tee "$test_dir/console.log"
export HYBRID_VALIDATION_START_STEP="$start_step"
export HYBRID_EXPECT_ROLLOUTS=$((TRAIN_BATCH_SIZE * ROLLOUT_N))
export HYBRID_EXPECT_VAL=$((validation_puzzles * VAL_ROLLOUT_N))
PYTHONPATH="$LADDER_HOME/tools:$PYTHONPATH" python - "$VERL_FILE_LOGGER_PATH" "$OUTPUT_ROOT/$RUN_NAME" "$test_dir/passed.json" "$mode" "$training_steps" <<'PY'
import json,sys
from pathlib import Path
from run_state import write_json
rows=[json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines() if x.strip()]
steps={r['step']:r['data'] for r in rows}
if sys.argv[4]=='eval':
    import os
    step=int(os.environ['HYBRID_EVAL_STEP'])
    samples=[json.loads(x) for x in (Path(sys.argv[2])/'val_rollouts'/f'{step}.jsonl').read_text().splitlines()]
    expected=int(os.environ.get('HYBRID_EXPECT_VAL','2048'))
    assert len(samples)==expected, (len(samples), expected)
    assert any(k.startswith('val-core/') for m in steps.values() for k in m), 'No evaluation metrics'
    write_json(sys.argv[3], {'passed':True,'mode':'eval','validation_rollouts':expected,
        'output_characters':sum(len(x.get('output') or '') for x in samples),
        'assistant_tokens':sum(v for x in samples if isinstance((v:=x.get('assistant_generated_tokens_tokenized')),(int,float))),
        'metrics':steps})
    sys.exit(0)
training_steps=int(sys.argv[5])
import os
start_step=int(os.environ.get('HYBRID_VALIDATION_START_STEP','0'))
target_step=start_step+training_steps
for step in range(start_step+1,target_step+1):
    m=steps[step]
    assert m.get('online_rsft/total')==int(os.environ.get('HYBRID_EXPECT_ROLLOUTS','2048')), 'Wrong rollout count'
    if os.environ.get('HYBRID_ALLOW_ZERO_ACCEPTED','0')!='1':
        assert m.get('online_rsft/accepted',0)>0 and m.get('actor/sft_updates',0)>0, 'No actual weight update'
    assert m['actor/sft_updates']==(m['online_rsft/accepted']+63)//64, 'Wrong global SFT minibatch schedule'
    assert m.get('timing_s/update_weights',0)>0, 'No weight handoff'
    assert len((Path(sys.argv[2])/'rollouts'/f'{step}.jsonl').read_text().splitlines())==int(os.environ.get('HYBRID_EXPECT_ROLLOUTS','2048'))
assert len((Path(sys.argv[2])/'val_rollouts'/f'{target_step}.jsonl').read_text().splitlines())==int(os.environ.get('HYBRID_EXPECT_VAL','32'))
assert any(k.startswith('val-core/') for k in steps[target_step]), 'No post-update validation'
write_json(sys.argv[3], {'passed':True,'steps':training_steps,'start_step':start_step,'target_step':target_step,'rollouts_per_step':int(os.environ.get('HYBRID_EXPECT_ROLLOUTS','2048')),'metrics':steps})
PY
if [[ "$mode" == eval ]]; then
  echo "HYBRID EVALUATION PASSED: $validation_puzzles puzzles x $VAL_ROLLOUT_N attempts"
else
  echo "HYBRID CHECK PASSED: $training_steps generation/update transitions plus post-update validation"
fi
