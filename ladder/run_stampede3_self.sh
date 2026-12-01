#!/usr/bin/env bash
# Run from an existing Stampede3 allocation. status and export also work on the login node.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
profile=stampede3-self-matched
run_name="whale_self-$profile-s42"
mode="${1:-run}"
shift || true
case "$mode" in
  prepare|run|all|compare|confirm|status|export) ;;
  *) echo "Usage: bash $0 {prepare|run|all|compare|confirm|status|export}" >&2; exit 2 ;;
esac

export LADDER_ROOT="${LADDER_ROOT:-${SCRATCH:?Stampede3 SCRATCH is not set}/krill/whale-self-s42}"
export LADDER_MODEL_CACHE="${LADDER_MODEL_CACHE:-${WORK:?Stampede3 WORK is not set}/krill/hf-cache}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$LADDER_ROOT/cache/pip}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LADDER_ROOT/cache}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$LADDER_ROOT/cache/conda-pkgs}"
export npm_config_cache="${npm_config_cache:-$LADDER_ROOT/cache/npm}"
artifacts="${KRILL_ARTIFACTS:-${WORK:?Stampede3 WORK is not set}/krill/artifacts/whale-self-s42}"
state="$LADDER_ROOT/runs/cycles/$run_name"
control="$LADDER_ROOT/stampede3"
comparison="$LADDER_ROOT/runs/checkpoint-comparison"
confirmation="$LADDER_ROOT/runs/holdout-confirmation"
export CHESS_DATA_FINGERPRINT=91c2fe70efad772c

readout() {
  local python=python3
  if [[ -x "$LADDER_ROOT/venv/bin/python" ]]; then python="$LADDER_ROOT/venv/bin/python"; fi
  "$python" "$repo/tools/stampede3_report.py" "$1" --state "$state" --control "$control" \
    --comparison "$comparison" --artifacts "$artifacts" "${@:2}"
}
export_confirmation() {
  "$LADDER_ROOT/venv/bin/python" "$repo/tools/checkpoint_confirmation_report.py" \
    "$confirmation" "$artifacts/holdout-confirmation"
}
if [[ "$mode" == status || "$mode" == export ]]; then
  if [[ "$mode" == export ]]; then
    mkdir -p "$control"
    exec 9>"$control/run.lock"
    flock -n 9 || { echo "The active launcher will export the results; try again after it stops." >&2; exit 1; }
  fi
  readout "$mode" "$@"
  if [[ "$mode" == export && -f "$confirmation/passed.json" ]]; then export_confirmation; fi
  exit
fi
[[ $# == 0 ]] || { echo "Unexpected arguments for $mode" >&2; exit 2; }
[[ -n "${SLURM_JOB_ID:-}" && "$(hostname -s)" != login* ]] || {
  echo "Run $mode from a Stampede3 compute allocation, after idev returns a compute shell." >&2
  exit 2
}

cd "$repo"
mkdir -p "$control" "$PIP_CACHE_DIR" "$LADDER_MODEL_CACHE"
exec 9>"$control/run.lock"
flock -n 9 || { echo "Another prepare/run command owns $LADDER_ROOT" >&2; exit 1; }
attempt="$control/job-${SLURM_JOB_ID}-$(date -u +%Y%m%dT%H%M%S)-$$"
mkdir "$attempt"
exec > >(tee -a "$attempt/console.log") 2>&1

stage() {
  printf '%s\n' "$1" > "$control/.stage-$$"
  mv -f "$control/.stage-$$" "$control/stage"
  printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$1"
}
finish() {
  local result=$?
  if (( result != 0 )); then stage "stopped ($result); see $attempt/console.log"; fi
}
trap finish EXIT

export LADDER_GCC_MODULE="${LADDER_GCC_MODULE:-gcc}"
module load "$LADDER_GCC_MODULE"
if [[ -n "${KRILL_CUDA_MODULE:-}" ]]; then module load "$KRILL_CUDA_MODULE"; fi
export CC="$(command -v gcc)" CXX="$(command -v g++)"
export CUDAHOSTCXX="$CXX"
revision="$(git rev-parse HEAD)"
echo "job=$SLURM_JOB_ID host=$(hostname) revision=$revision"
echo "runtime=$LADDER_ROOT artifacts=$artifacts"
echo "host compiler: $("$CXX" -dumpfullversion)"

prepare() {
  local data="$LADDER_ROOT/WHALE/domains/chess_puzzles/data/chess_puzzle" actual source
  stage "preparing environment and matched chess data"
  if [[ -n "${CHESS_DATA_FROM:-}" ]]; then
    source="$(python3 tools/data_fingerprint.py "$CHESS_DATA_FROM" | tail -1)"
    [[ "$source" == "$CHESS_DATA_FINGERPRINT" ]] || {
      echo "CHESS_DATA_FROM has fingerprint $source; expected $CHESS_DATA_FINGERPRINT."; exit 1;
    }
    if [[ -d "$data" ]] && ! { actual="$(python3 tools/data_fingerprint.py "$data" 2>/dev/null | tail -1)" && [[ "$actual" == "$source" ]]; }; then
      [[ ! -e "$state/cycle-plan.json" ]] || { echo "Refusing to replace the data of a started experiment."; exit 1; }
      mv "$data" "$data.unmatched-$(date -u +%Y%m%dT%H%M%S)"
      rm -f "$control/prepared-revision"
    fi
  fi
  if [[ ! -s "$control/prepared-revision" || "$(cat "$control/prepared-revision")" != "$revision" ]]; then
    SKIP_27B=1 INSTALL_SKIP_GPU_KERNELS=1 INSTALL_PROFILE="$profile" bash setup/install.sh
    "$LADDER_ROOT/venv/bin/python" -m pip install -c "$repo/setup/constraints/psc-py311-cu130.txt" 'matplotlib==3.10.8'
    printf '%s\n' "$revision" > "$control/.prepare-$$"
    mv -f "$control/.prepare-$$" "$control/prepared-revision"
  fi
  actual="$(python3 tools/data_fingerprint.py "$data" | tail -1)"
  [[ "$actual" == "$CHESS_DATA_FINGERPRINT" ]] || {
    echo "Chess data mismatch: expected $CHESS_DATA_FINGERPRINT, got $actual."
    exit 1
  }
}

select_gpus() {
  local uuid name driver devices
  local -a selected=()
  devices="$(nvidia-smi --query-gpu=uuid,name,driver_version --format=csv,noheader)"
  printf '%s\n' "$devices" | tee "$attempt/gpus.csv"
  while IFS=, read -r uuid name driver; do
    uuid="${uuid//[[:space:]]/}"
    driver="${driver//[[:space:]]/}"
    [[ "$uuid" == GPU-* && "$name" == *H100* ]] || continue
    [[ "${driver%%.*}" =~ ^[0-9]+$ ]] && (( ${driver%%.*} >= 580 )) || {
      echo "Pinned CUDA 13 environment requires an R580 or newer driver. Got $driver."
      exit 1
    }
    selected+=("$uuid")
    if (( ${#selected[@]} == 2 )); then break; fi
  done <<< "$devices"
  [[ "${#selected[@]}" == 2 && "${selected[0]}" != "${selected[1]}" ]] || {
    echo "Could not select two distinct H100 GPUs."
    exit 1
  }
  export CUDA_VISIBLE_DEVICES="${selected[0]},${selected[1]}"
  export LADDER_JOB_GPUS="$CUDA_VISIBLE_DEVICES"
  echo "Using $CUDA_VISIBLE_DEVICES"
}

gpu_checks() {
  # The Conda runtime is also used by arm_env/preflight. Match it for the direct NCCL probe.
  export LD_LIBRARY_PATH="$LADDER_ROOT/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  local python="$LADDER_ROOT/venv/bin/python"
  "$python" -c 'import torch; assert torch.cuda.device_count() == 2; print(torch.__version__, torch.version.cuda)'
  if [[ "$mode" == compare ]]; then
    stage "preparing vLLM inference kernels"
    bash setup/install_gpu_kernels.sh --inference-only
    stage "checkpoint comparison inference preflight"
    bash setup/preflight.sh whale_self "$profile" --inference-only
    return
  fi
  stage "GPU kernels"
  if ! "$python" setup/check_causal_conv1d.py; then
    bash setup/install_gpu_kernels.sh
  elif [[ ! -s "$control/kernel-revision" || "$(cat "$control/kernel-revision")" != "$revision" ]]; then
    bash setup/install_gpu_kernels.sh
  fi
  printf '%s\n' "$revision" > "$control/.kernel-$$"
  mv -f "$control/.kernel-$$" "$control/kernel-revision"
  stage "NCCL and WHALE preflight"
  "$python" -m torch.distributed.run --standalone --nproc_per_node=2 tools/modal_gpu_probe.py --nccl
  bash setup/preflight.sh whale_self "$profile"
}

if [[ "$mode" == prepare ]]; then
  prepare
  stage "CPU preparation complete"
  exit
fi

job="$(scontrol show job -o "$SLURM_JOB_ID")"
if [[ " $job " != *' Partition=h100 '* || " $job " != *' NumNodes=1 '* ]]; then
  echo "This run needs a one-node Stampede3 h100 allocation."; exit 2
fi
select_gpus
end="$(tr ' ' '\n' <<< "$job" | sed -n 's/^EndTime=//p')"
if [[ -n "$end" ]] && end_epoch="$(date -d "$end" +%s 2>/dev/null)"; then
  printf '%s\n' "$end_epoch" > "$control/.deadline-$$"
  mv -f "$control/.deadline-$$" "$control/deadline"
  export LADDER_PHASE_DEADLINE_UNIX="$((end_epoch - 1800))"
else
  echo "Slurm did not provide a usable end time for job $SLURM_JOB_ID." >&2
  exit 2
fi

if [[ "$mode" == confirm ]]; then
  if [[ ! -s "$comparison/passed.json" || ! -s "$comparison/results.json" || ! -x "$LADDER_ROOT/venv/bin/python" ]]; then
    echo "Holdout confirmation requires the completed checkpoint comparison and its installed environment in $LADDER_ROOT." >&2
    exit 1
  fi
  if [[ ! -f "$confirmation/passed.json" ]]; then
    if (( $(date +%s) >= LADDER_PHASE_DEADLINE_UNIX )); then
      echo "Allocation is in its last 30 minutes. Run confirm on the next allocation." >&2
      exit 1
    fi
    stage "checking the existing inference environment for holdout confirmation"
    bash setup/preflight.sh whale_self "$profile" --inference-only
    (
      export ARM=whale_self PROFILE="$profile"
      source ladder/arm_env.sh
      stage "preparing the 256 confirmation puzzles"
      # Only the public puzzle reader needs Hub access. Keep solver loading offline.
      HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python "$repo/tools/checkpoint_holdout_data.py" "$DOMAIN_DIR" "$confirmation"
      stage "scoring the three fixed harnesses on the confirmation puzzles"
      python "$repo/tools/checkpoint_confirmation.py" "$state" "$comparison" "$confirmation"
    )
  fi
  stage "exporting holdout confirmation"
  export_confirmation
  stage "holdout confirmation complete"
  exit 0
fi

if [[ "$mode" == compare ]]; then
  # Catch an unstaged run before consuming the allocation on package installation.
  for input in passed.json cycle-plan.json whale_self-c1-search/harness-run-dir \
      whale_self-c1-search/passed.json whale_self-c10-search/passed.json \
      "c10-train/checkpoints/$run_name/global_step_10/hf/.merge_complete"; do
    if [[ ! -f "$state/$input" ]]; then
      echo "Missing comparison input: $state/$input" >&2
      echo "On the login node, stage the finished Modal run with tools/stage_modal_comparison.py." >&2
      exit 1
    fi
  done
fi
prepare
gpu_checks
report_result=0
if [[ "$mode" != compare ]]; then
  if [[ ! -s "$control/proposer-check-revision" || "$(cat "$control/proposer-check-revision")" != "$revision" ]]; then
    stage "local 4B proposer check"
    LADDER_CHECK_OUT="$attempt/proposer-check" bash ladder/proposer_check.sh whale_self
    printf '%s\n' "$revision" > "$control/.proposer-check-$$"
    mv -f "$control/.proposer-check-$$" "$control/proposer-check-revision"
  fi
  stage "running whale_self"
  bash ladder/run_cycles.sh whale_self "$profile"
  stage "exporting whale_self results"
  readout export || report_result=$?
  if (( report_result != 0 )); then echo "Report export failed. Raw results are saved in $state." >&2; fi
fi

if [[ "$mode" == compare || "$mode" == all ]]; then
  if [[ "$mode" == all && -n "${end_epoch:-}" ]] && (( end_epoch - $(date +%s) < 3 * 3600 )); then
    stage "whale_self complete; checkpoint comparison deferred for walltime (use compare)"
    exit "$report_result"
  fi
  stage "checkpoint comparison"
  (
    export ARM=whale_self PROFILE="$profile"
    source ladder/arm_env.sh
    python "$repo/tools/checkpoint_comparison.py" "$state" "$comparison"
  )
  readout export
  report_result=0
fi
(( report_result == 0 )) || exit "$report_result"
stage "complete"
