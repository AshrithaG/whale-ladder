# whale-ladder

Runs WHALE's chess experiment (Qwen3.5-4B, Lichess puzzles) with the harness
proposer swapped across a ladder of models, to test whether a small model can
improve its own agent. Model revisions, data fingerprints and the Claude Code
proposer scaffold are fixed across arms. Profiles select the training/search
budget and GPU layout; the PSC compatibility and execution changes are
described below.

| Arm | Proposer model | Where the proposer runs |
|---|---|---|
| `rsft_only` | none (weight updates only, the baseline) | no proposer |
| `whale_deepseek` | DeepSeek Flash (strong) | provider API |
| `whale_qwen27b` | Qwen3.8-27B (medium) | GPU 1, taking turns with a solver |
| `whale_qwen4b` | Qwen3.5-4B base weights, frozen (weak) | GPU 1, taking turns with a solver |
| `whale_self` | the checkpoint just trained (self-improvement) | GPU 1, taking turns with a solver |

## At a glance

### One arm, start to finish

```mermaid
flowchart TD
    S(["Start<br/>Qwen3.5-4B + WHALE's base harness h0"]) --> T

    subgraph CYC ["One cycle: repeated CYCLES times (4 in the real runs)"]
        T["<b>1. Train</b><br/>13 steps; each step = 256 puzzles x 8 attempts<br/>the model learns only from the attempts that solved the puzzle"]
        T --> CK["Checkpoint saved<br/>and converted so vLLM can serve it"]
        CK --> P

        subgraph SRCH ["Harness search: repeated SEARCH_ITERS times (6)"]
            P["<b>2. Propose</b><br/>the arm's proposer reads recent failures<br/>and writes 3 new harness files"]
            P --> V{"<b>3. Valid?</b><br/>loads, has the required functions,<br/>uses an assigned slot"}
            V -- no --> R["Rejected and logged<br/>(counts as a failed edit, never repaired)"]
            V -- yes --> SC["<b>4. Score</b><br/>256 harness-search puzzles, 1 attempt each"]
            SC --> A["<b>5. Accept</b><br/>the best harness scored so far,<br/>which can be the current one"]
            R --> A
        end
    end

    A --> Q{"More cycles?"}
    Q -- "yes: train with the accepted harness" --> T
    Q -- no --> F["<b>6. Final test</b><br/>256 held-out puzzles x 8 attempts<br/>last checkpoint + last accepted harness"]
    F --> OUT(["results.json<br/>per-cycle scores, rejected edits with reasons, final test score"])
```

`rsft_only` runs steps 1 and 6 only (same training budget, no harness search),
so it shows what training alone achieves.

### What changes between arms

Only **who writes the harnesses in step 2**. Everything else is identical for all five arms: the base model, the puzzles (data fingerprint `91c2fe70efad772c`), the schedule, the Claude Code proposer scaffold and prompt, the validation rule in step 3, and the scoring.

### Where each step runs (2 H100s per arm)

| Step | GPU 0 | GPU 1 |
|---|---|---|
| 1. Train | training + generating attempts (shared) | training + generating attempts (shared) |
| 2. Propose | solver (idle) | proposer awake, second solver asleep |
| 4. Score | solver | second solver awake, proposer asleep |

Switching GPU 1 between proposer and solver takes about a second (vLLM sleep/wake). The DeepSeek arm needs no proposer GPU, so both solvers stay awake. On cerlab23's single 4090 (`mini4090`), one solver and the proposer share the GPU side by side.

### How we know it works before spending GPU hours

```mermaid
flowchart LR
    L1["<b>1. Mock run</b><br/>CPU, fakes<br/>minutes"] --> L2["<b>2. Proposer check</b><br/>4090<br/>minutes"]
    L2 --> L3["<b>3. Replay B1 search</b><br/>4090<br/>~20 min"]
    L3 --> L4["<b>4. Mini loop</b><br/>4090, 0.8B solver<br/>~1 h"]
    L4 --> L5["<b>5. H100 check</b><br/>1 cycle, 1 step<br/>1 h"]
    L5 --> L6["<b>6. Real runs</b><br/>all arms, sbatch<br/>days"]
```

Move right only when the current layer passes; details and commands are in the testing-ladder section below.

## Candidate: persistent two-GPU validation

PRs 1–4 are merged into `main`. `run_cycles.sh` now invokes one
`tools/cycle_controller.py` for every arm. The `h100` and `persistent-smoke`
profiles use persistent search within each search phase on **two H100s**.
At training boundaries, local 27B runs default to closing all search servers
and starting new servers from the next trained checkpoint, because sleeping
weights also occupy host RAM. Other persistent arms default to sleep across
training. Fixed 4B/27B proposers stay frozen; the self proposer follows the
solver; the API arm has only two local solver servers; `rsft_only` starts none.
Export `LADDER_SEARCH_TRAIN_BOUNDARY=close` or `sleep` to choose explicitly.
The resolved policy is recorded in `cycle-plan.json`; older plans and changed
policies are rejected and require fresh outputs. Controller and process-cleanup
tests cover this lifecycle; GPU validation remains specific to the tested runtime.
Set `LADDER_PERSISTENT_SEARCH=0` with `h100` to exercise standalone restart mode through
the same controller. Each arm still needs a short real-GPU validation before
comparative research runs; simulated model RPCs cannot establish GPU memory
fit, CUDA compatibility, or real-model checkpoint reload correctness.

The [November 2 PSC trial](benchmarks/psc-validation-20261102.json) completed
cycle 1 with real models: 2,048 training rollouts, 89 accepted samples, two
optimizer updates, a saved checkpoint and a full three-slot harness search.
Cycle 2 generated all 2,048 rollouts with 291 positive scores, but the two-hour
allocation expired during its weight update. No cycle 2 checkpoint was saved.
**Full GPU validation remains incomplete:** checkpoint refresh into the same
search servers, the second search and final evaluation have not been verified.
The new shared controller, its extended proposer policies, and the full
research schedule need their own GPU checks.
These partial results establish execution progress, not a research conclusion.

For team use, start with a short run for the intended arm and the shared data
fingerprint before committing the longer `h100` budget. The PSC
submitter below requests four hours; the interrupted trial reused an existing
two-hour allocation and is not a measurement of a complete validation's runtime.

```bash
bash ladder/run_cycles.sh whale_qwen4b persistent-smoke
# The same short schedule is available for each intended arm:
# bash ladder/run_cycles.sh whale_self persistent-smoke
```

The profile runs two cycles, each with one 256-puzzle × 8-attempt training
batch, a weight update, and one three-candidate search iteration. Each usable
candidate is scored on 256 puzzles once. The final model/harness is evaluated
on the held-out 256 puzzles × 8 attempts. This is a validation schedule. The
separate `h100` profile selects the team's longer budget: four cycles of
13 training batches and six search iterations. These are different schedules;
a successful smoke run would not validate the full research budget or make
it a direct reproduction of the paper.

Search processes start after cycle 1 training. With the `sleep` boundary
policy they drain and sleep before the next training phase; a fresh sleep
receipt and GPU-memory check gate training. After training, both solver
replicas reload the new checkpoint and clear prefix caches. With `close`
(the local 27B default), complete server shutdown must succeed before training
starts, no sleep receipt is passed, and the next search starts new servers
from the new checkpoint. Both policies verify that solver replicas agree,
solver checksums changed, and frozen proposer checksums stayed fixed. The
self proposer must match the new solver checksum. Receipts distinguish planned
restarts, restarts after an interrupted invocation, and continuous refresh;
a planned restart does not establish uninterrupted server persistence.
A shutdown, startup, or weight verification failure stops the run; no automatic
failure recovery or candidate repair is attempted. The API arm has no local
proposer and both solvers stay awake during search. Model and dataloader state
carry between phases; Adam state resets as in PR4.

The pinned local 27B proposer keeps its default `xhigh` reasoning when
`QWEN27B_REASONING_EFFORT` is unset. Set it to `medium` to send the matching
chat-template setting through both named and wildcard proxy routes. Unsupported
translated top-level reasoning labels are dropped without changing token or
tool limits. Reasoning effort is part of the saved plan; changing it requires
fresh outputs. `LADDER_MEDIUM_WRITE_GATE=1` also requires a successful live
Write-tool check before harness search. Search executes every configured
iteration even when an early candidate solves every scoring puzzle.

Preflight allows 900 seconds for configuration composition, server startup
allows 2700 seconds for cold compilation, and full weight checksums allow
1200 seconds for the worker RPC and 1230 seconds for its HTTP request. These
limits retain the functional and complete-weight checks and do not extend
the scheduler allocation.

Optional operations helpers can place checkpoints through
`LADDER_CHECKPOINT_STORAGE_HELPER` and authenticate an opted-in SFT microbatch
through `LADDER_SFT_SELECTION_HELPER`. The default microbatch remains 1;
an explicit value must be 1, 2 or 4. The selection helper is opt-in: when
`LADDER_SFT_SELECTION_HELPER` is set it must be the immutable
`/opt/whale-ops/microbatch.py`, run before actual training. The global SFT minibatch
stays 64. Completed and dirty training attempts are checked before either
helper runs. Site-specific helper implementations and run records are managed
separately from this repository.

The training launcher also performs a quick post-update evaluation on the
first 16 test puzzles, with two attempts each. These samples do not enter
SFT or the separate 256-puzzle harness-search split, but their metrics are
observed before the final test. This smoke run verifies execution and is
not an untouched-test research result.

Invalid candidate Python is skipped and recorded. Missing output consumes
its requested slot as `rejected_missing`; it is not replaced. Valid candidates
are evaluated; an entirely invalid iteration keeps the incumbent. PR4's
manifest-name aliases and recovery from malformed manifests are retained.
Metadata errors are recorded separately from requested-slot counts. Scoring
and infrastructure failures still fail the run.
WHALE assigns slot names after existing numbered folders, so names can have
gaps. Slot accounting uses the iteration and its assigned names, rather than
assuming a consecutive range such as `h1` through `h6`.

Outputs use PR4's `$OUT_ROOT/cycles/<arm>-<profile>-s<seed>/` layout. Search
receipts record evaluated/rejected/missing counts, server PIDs, checksums and
the original server-log directory. Each invocation records source hashes.
Completed phases may be reused with the same `cycle-plan.json` and incoming state;
unfinished phases are preserved under `.unfinished-*` and rerun. There is no
in-place candidate repair or partial-search recovery. Use a fresh output root
when switching lifecycle mode or migrating outputs from the older controllers;
the shared controller rejects unversioned or mismatched saved plans.

### CPU validation

On Linux, after `setup/install_mock.sh`, run `ladder/mock_run.sh` and
`ladder/mock_persistent.sh`. The first runs all five arms in restart mode.
The latter checks two persistent cycles with an unassigned
numbered folder, missing functions and an empty proposal, changing solver
weights, unchanged server PIDs/proposer weights, checkpoint/harness handoffs,
resume, and cleanup, then exercises the API, frozen 27B, self and training-only
arms through the same controller. All model responses and training are fakes.
The [shared-controller CPU evidence](benchmarks/shared-controller-cpu.json)
records 68 passing Linux unit tests, the 56-check restart-mode audit, and
all-arm persistent-cycle checks. It preserves the failed backend-handoff
attempt separately from the successful corrected run. GPU validation remains
pending.
The [CPU evidence record](benchmarks/persistent-candidate-cpu.json) separates
these simulated checks from the real PSC package-installation checks.
On a Mac, the same Linux checks can run in Docker:

```bash
docker build -f tests/mock/Dockerfile -t whale-ladder-cpu .
mkdir -p /tmp/whale-ladder-cpu-results
docker run --rm --cpus=4 --memory=4g \
  --mount type=bind,source=/tmp/whale-ladder-cpu-results,target=/results \
  whale-ladder-cpu
```

Use a fresh results directory for an independent run. All model serving,
training and API calls in these mocks are simulated; no provider credits are
used. Logs are retained in the results directory.

### Isolated PSC installation

Use a new installation root. Existing models and the exact shared dataset
can be reused as inputs while Python packages and patched WHALE remain
separate from the historical installation:

```bash
python3 tools/submit_candidate.py --account YOUR_ACCOUNT \
  --root /absolute/path/to/new-candidate-work \
  --model-cache /absolute/path/to/existing/hf \
  --data-from /absolute/path/to/shared/parquet-files \
  --fingerprint SHARED_DATASET_FINGERPRINT
```

The CPU setup job selects Python 3.11.18, Claude Code 2.1.197 and the captured
Linux/CUDA-13 dependency constraints in
`setup/constraints/psc-py311-cu130.txt`. Constraints were captured from the
working PSC environment. A separate clean environment passed installation
and `pip check` on 2026-11-02 (runtime `f6b60cd`, setup job `50120240`, 13m23s). Its installed
package versions matched the constraints, and the patched WHALE source
matched a reconstruction from the pinned upstream commit and this branch's
patches. CPU setup defers GPU kernel checks.

The submitter writes `job-config.json` with the paths/revision and passes it
as a positional argument to both jobs, so startup does not depend on custom
variables surviving Slurm's environment export. `latest-submission.json`
records both job IDs; an existing record prevents accidental duplicate
submissions. `--setup-only` submits just the CPU job.

GPU validation has an `afterok:<setup-job-id>` dependency. It requests two
H100s for four hours, checks GPU kernels and preflight, then runs the two
cycles and final test. Its control directory is
`$LADDER_ROOT/jobs/candidate-<job-id>/`. Success releases the allocation
immediately. Failure, including missing startup configuration, also releases
it by default and preserves the worker's nonzero exit code.
For an interactive diagnosis session only, set
`LADDER_FAILURE_HOLD_SECONDS=1200` before submission (allowed range: 0–1200,
default: 0). During that hold, creating `retry` in the control directory
requests another attempt. There are no automatic retries. All diagnosis holds
share one deadline measured from the first failure; manual retries cannot
reset it. Successful retries exit immediately. Slurm's own deadline can end
the allocation earlier. The allocation owner launches the worker in a separate
`srun` step and never cancels another job. Submit
from a clean checkout: validation requires the prepared and running code
revisions to match.

### CPU-only preparation on Modal

With Python 3.14 and the `modal==1.6.3` client connected to your workspace,
run from a clean, published checkout:

```bash
python tools/modal_candidate.py --data /path/to/the/shared/parquets \
  --fingerprint SHARED_DATASET_FINGERPRINT --output /tmp/whale-ladder-modal-cpu.json
```

This verifies and uploads the three existing parquet files, builds a cached
CUDA-13/Ubuntu image using the existing installer and package constraints,
and caches the pinned 4B weights in a Modal Volume. All preparation functions
use CPUs; no GPU function is defined or launched. CPU/memory and applicable
storage charges still apply. The receipt records the image ID, code revision,
package versions, compiler and dataset checks, and explicitly leaves GPU
validation pending. The `modal-smoke` profile uses the same experiment as
`persistent-smoke`, with the container's compiler replacing PSC modules.
GPU execution is a separate step; this command does not run the experiment.

The [Modal CPU evidence](benchmarks/modal-candidate-cpu.json) records a clean
installation at `877a4f4` on 2026-11-02: 297 installed packages, zero constraint
mismatches, the exact PSC dataset, and pinned 4B weights. A second CPU container
successfully reopened the saved image and model Volume. H100 validation remains
pending; this establishes CPU preparation and cache reuse only.

### First Modal GPU validation (launch requires spending approval)

`tools/modal_gpu.py` wraps the existing installer, preflight and persistent
cycle runner. Its default action only checks local source identity and prints
a plan; it starts no Modal App. The default saved image runs experiment code
at `877a4f4`, while the wrapper is serialized separately and retained with its
source hashes. Changes to the image's experiment files are rejected before
launch. The default image ID belongs to the original author's Modal workspace;
teammates must use `--cpu-receipt` with their own successful preparation JSON
from `tools/modal_candidate.py` (or `tools/modal_gpu_image.py` with their own
`--base-image`). Usage is billed to the Modal workspace that launches the run.

```bash
# In the isolated Modal client environment (modal==1.6.3), from a clean commit:
# CPU-only: reuse the saved installation, update source and verify logging.
python tools/modal_gpu_image.py --output .candidate-control/logging-image.json
python tools/modal_gpu.py --trial validation-20261102-b \
  --cpu-receipt .candidate-control/logging-image.json

# Paid operation: run only after checking PSC state and approving the budget.
python tools/modal_gpu.py --trial validation-20261102-b --launch \
  --cpu-receipt .candidate-control/logging-image.json \
  --receipt .candidate-control/modal-gpu-20261102/submission-b.json
```

The request is one container with `H100!:2` (no H200 substitution), 24 physical
CPU cores, 256 GiB RAM and 512 GiB scratch quota. CPU and memory limits equal
their requests. The function has a 230-minute execution timeout, with a
220-minute work deadline to leave time for cleanup, and a separate ten-minute
startup timeout. The planning envelope is four hours including startup,
approximately **$44.30 compute** at the November 2, 2026 list rates, plus
applicable storage/egress. This is an estimate, not a provider-enforced dollar
cap. Historical development timings suggest 1.75–2.5 hours; this exact image
and candidate have no measured GPU runtime yet. See Modal's
[pricing](https://modal.com/pricing), [resource limits](https://modal.com/docs/guide/resources)
and [GPU selection](https://modal.com/docs/guide/gpu).

Before model work, the wrapper checks the baked CPU receipt and runtime source
hashes, records the CUDA-to-GPU-UUID mapping and resources, requires at least
200 GiB free scratch, and runs a real two-rank NCCL all-reduce. It then invokes
`install_gpu_kernels.sh`, `preflight.sh whale_qwen4b modal-smoke`, and
`run_cycles.sh whale_qwen4b modal-smoke`. Experiment children clear Modal's
`PYTHONPATH`/`PYTHONHOME`; the provider parent environment remains intact.

Each trial uses a new `whale-ladder-gpu-<trial>` Volume mounted only at
`/opt/whale-work/runs`. Model cache stays mounted at `/models`. The wrapper
redirects WHALE's candidate-run directory and preflight outputs into that
results Volume, preserving raw accepted/rejected harnesses and configuration.
`modal-control/` contains the plan, exact wrapper/probe sources, CPU receipt,
host mapping, phase logs/timings, kernel package inventory and completion or
failure receipt. The ordinary cycle layout remains
`cycles/whale_qwen4b-modal-smoke-s42/`.

The App is detached and submits a single invocation; the local receipt records
its App and FunctionCall IDs. A client disconnect after submission does not
cancel the detached run. A local error before that receipt is complete is
ambiguous: inspect live Apps before resubmitting. Automatic input retries are
disabled. Modal can still replay inputs after preemption, so a committed start
marker refuses to execute a second experiment in the same results Volume.
Preemption, OOM or a hard kill may prevent finalization; completed commits and
Volume background commits remain, but an interrupted write is not guaranteed.
See [detached Apps](https://modal.com/docs/guide/apps) and
[preemption](https://modal.com/docs/guide/preemption).

```bash
modal container list --app-id APP_ID --json
modal app logs APP_ID --timestamps
modal volume get whale-ladder-gpu-validation-20261102-a /modal-control/status.json -
# After execution, retrieve the complete evidence/checkpoints to a fresh path:
modal volume get whale-ladder-gpu-validation-20261102-a / /path/to/fresh-evidence
```

Phase boundaries explicitly commit the Volume; active subprocess output goes
directly to persistent log files. The wrapper's `execution-completed.json`
means the existing commands returned success, **not** that the raw audit is
complete. Verify 2,048 training rollouts per cycle, positive accepted samples
and optimizer updates, three consumed candidate slots per cycle, correct
checkpoint/dataloader/harness handoffs, stable search-server PIDs, agreeing and
changing full solver checksums, a fixed proposer checksum, and 2,048 final test
rollouts. An incomplete invariant keeps GPU validation incomplete. No paid GPU
validation has been performed by the launcher preparation work.

Local wrapper checks (no provider calls or GPUs):
`python -m unittest discover -s tests -p test_modal_gpu.py`.

### Live logging and measurement meanings

The `modal-smoke` profile enables the existing opt-in rollout completion
instrumentation. It counts completed, exceptional and cancelled attempts in
training, quick post-update validation, harness evaluation and the final test.
A completed attempt may be an incorrect answer. Accepted RSFT samples and
optimizer updates are separate batch-end metrics. Async gather and candidate
result ordering are preserved; there are no extra model requests, retries or
candidate opportunities. The installer saves original sources and records the
before/after/helper hashes.

```bash
python tools/modal_gpu_status.py \
  --receipt .candidate-control/modal-gpu-20261102/submission-b.json
# The same observation as machine-readable JSON:
python tools/modal_gpu_status.py \
  --receipt .candidate-control/modal-gpu-20261102/submission-b.json --json
```

The observer runs in the existing container, writes a heartbeat every ten
seconds, and preserves `modal-control/live.json` plus `telemetry.jsonl`.
Snapshots include worker counts/update ages, CPU/RAM and GPU utilization/HBM,
and available vLLM metrics: generated tokens, token rate, HTTP model responses,
running/waiting requests, KV-cache usage and preemptions. HTTP responses are not
completed puzzle rollouts. Missing worker snapshots or missing metrics mean
unavailable observations, not zero work. A readiness check verifies logging
before model startup; observation errors are recorded explicitly. No observer
action restarts work or changes experiment decisions.
The PSC validation wrapper marks completion only after all phases return
normally; termination signals and phase failures write a failed status with a
return code. A hard kill can prevent finalization, so check Slurm state and
the phase/pass receipts alongside the last heartbeat. The interrupted November
2 runtime incorrectly wrote `completed` on timeout; this branch fixes that
finalization path, but does not rewrite the original trial's evidence.
If the storage API returns a partially published live snapshot, the status
reader falls back to the last complete telemetry-history row and shows its
actual age. It never treats an unreadable snapshot as zero completed attempts.

Worker snapshots live in each training/evaluation phase's `rollout-progress/`;
completed batch snapshots are retained in `finished/`. Search snapshots are
under each harness evaluation's output directory. Counters are throttled to
five-second or 64-completion boundaries, so they are recent lower bounds while
a batch is running. The final count must be checked against raw rollout files.

`phase-timing.jsonl` and `current-phase.json` record sequential controller
boundaries for training, parking, checkpoint merging, search preparation,
server startup/refresh, search and final evaluation. `timing-report.json` and
`results.json` collect those totals alongside existing trainer timers,
proposer-session costs/tokens/durations and search events. Nested timers may
overlap; they must not be added to controller wall time. Candidate attempt
execution includes model calls, harness work and reward checking; the new
search `evaluation-timing.json` separates that from aggregation/file writing.
It does not claim to isolate GPU generation from reward checking. Full raw
parameter-checksum responses are retained in `weight-checksums.jsonl`.

The logging image is derived from the verified CPU image using an exact Git
bundle from the local commit. It reuses the installed environment, checks
constraints/data/models and the logging entrypoint on CPUs, and
preserves the parent CPU receipt. Its source revision and image ID are recorded
separately from the parent `877a4f4` installation. The existing kernel installer
performs device detection and remains in the GPU phase, followed by the real
actor probe. The original image alone does not
contain these later logging changes.

Modal's filesystem can report virtual free capacity (the first trial reported
approximately 8 EiB). The host receipt flags such a value; it is not a physical
disk-capacity measurement. The function requests a 512 GiB scratch quota. Keep
that provider resource request and the raw filesystem result separate in any
resource audit.

The first Modal attempt was stopped by user request before a completed training
batch was saved, to add this logging. Its preflight passed; this does not count
as completion of either training cycle. Partial generated-attempt counts were
not observable, so a restart is a distinct validation attempt. The results
Volume and local raw evidence remain preserved.

## Running an arm: one command

For the matched WHALE self run and its checkpoint comparison on ACCESS
Stampede3, see the [Stampede3 runbook](docs/stampede3.md).
For the same experiment in your own Modal workspace, including a bounded
first cycle, resume and result downloads, see the [Modal self runbook](docs/modal-self.md).

`ladder/run_cycles.sh ARM PROFILE` runs one arm end to end on the two-GPU
layout: `CYCLES` x (train `STEPS_PER_CYCLE` steps with the current harness, then
search `SEARCH_ITERS` iterations and accept the best harness), then scores the
final model + harness on the held-out test puzzles. It chains
`ladder/hybrid_test.sh` (training) and `ladder/search_two_gpu.sh` (search),
resumes at the first unfinished phase when relaunched, and writes
`$OUT_ROOT/cycles/<ARM>-<PROFILE>-s<SEED>/results.json`. Every proposer
rung uses the same prompt, the same rules for invalid proposals (logged as
`rejected_invalid` and skipped, never repaired), and the same scoring.

| Profile | Where | Solver | Purpose |
|---|---|---|---|
| `mock` | any Linux CPU (cerlab23, PSC) | fakes | does the orchestration work? minutes |
| `mini4090` | cerlab23, 1 RTX 4090 | Qwen3.5-0.8B | do the real libraries work? about an hour |
| `persistent-smoke` | PSC, 2 H100s | Qwen3.5-4B | two real-size cycles with persistent search servers; per-arm GPU validation required |
| `h100` | PSC, 2 H100s | Qwen3.5-4B | the real runs |

The `h100` profile requests two H100s for every arm. Both GPUs generate training
rollouts and then participate in the weight update. During search, each GPU
serves one solver replica. Local proposers (4B, 27B and self) take turns with
the second solver on GPU 1 through sleep/wake; API proposers need no local
proposer server. The 27B proposer uses one GPU in this layout; its memory fit
and the complete cycle for each arm still require GPU validation. `rsft_only`
uses the same training budget with no harness search.

All arms use the same cycle controller for training, checkpoint/harness
handoffs, resume checks and final evaluation. Persistence controls server
lifetime within that controller. Use the same schedule, dataset and lifecycle
policy for comparative proposer runs, after short GPU validation for each
configuration. The training-only baseline naturally omits harness search.

## Know it works before a real job: the testing ladder

Each layer catches what the cheaper ones cannot; move up only when the layer
below passes. Real model checks run on GPU nodes; Linux CPU mocks can also run
in Docker on a laptop, as shown above.

| Layer | Command | Where | Catches | Time |
|---|---|---|---|---|
| 1. Mock run | `bash ladder/mock_run.sh` | cerlab23 or PSC, CPU | paths, hand-offs, manifest/invalid proposals, resume, cleanup, report | minutes |
| 2. Proposer format check | `bash ladder/proposer_format_check.sh ARM mini4090 B1_RUN_DIR` | cerlab23 4090 (DeepSeek via API) | can each proposer write valid candidates | minutes |
| 3. Replay B1's search | `bash ladder/search_two_gpu.sh OUT B1_CHECKPOINT 1` with `PROFILE=mini4090` | cerlab23 4090 | real model serving, scoring, the search loop | about 20 min |
| 4. Mini full loop | `bash ladder/run_cycles.sh ARM mini4090` | cerlab23 4090 | real training, checkpoint hand-off, several cycles | about an hour |
| 5. Per-arm persistent confirmation | `bash ladder/run_cycles.sh ARM persistent-smoke` | PSC, 2 H100s | H100 kernels, real batch sizes, checkpoint reload and server persistence; GPU result pending | measured by this validation |
| 6. Real runs | `ladder/run_cycles.sh ARM h100` in `sbatch` | PSC | the results | days |

**Layer 1 setup (once, CPU only):**

```bash
export LADDER_ROOT=$HOME/whale-ladder-mock
bash setup/install_mock.sh
bash ladder/mock_run.sh        # ends with N/N checks passed
```

The mock runs the real controller, runners, search engine, router, WHALE search
loop and chess scoring against fakes in `tests/mock/` (training, checkpoint
merge, vLLM, Claude Code, LiteLLM, nvidia-smi). Its fake proposer deliberately
writes broken Python, missing functions, wrong names, no output and a crash, and
one training phase fails once, to prove the pipeline records and survives them.

**Layers 2-4 setup on cerlab23 (once):**

```bash
export LADDER_ROOT=$HOME/whale-ladder-work CUDA_VISIBLE_DEVICES=0
INSTALL_PROFILE=mini4090 SKIP_27B=1 bash setup/install.sh   # installs Miniforge if conda is missing
```

B1's saved search directory and resume checkpoint come from Sumanth's Hugging
Face upload (the checkpoint must contain `actor/` and `data.pt`).

## Earlier four-GPU execution path

The diagram and operational sections through "Where things are written"
describe the earlier four-GPU scripts (`run_arm.sh`, `interactive_test.sh`,
`slurm/smoke.sbatch`). They use different profiles, output paths and completion
checks. `tiny` and `smoke` still require four GPUs: do not reduce those scripts'
GPU requests to two. They are not launchers for the two-GPU `h100` profile.
Use `run_cycles.sh ARM h100` for the current two-GPU path, or the explicit
persistent validation command above for the intended arm.

```text
weight phase   GPU 0-1  verl FSDP trainer (full fine-tune, online RSFT)
               GPU 2-3  vLLM rollout workers (8 attempts per puzzle)
               -> checkpoint global_step_N

harness phase  pre-hook: merge checkpoint to HF format, serve it as the solver,
               serve the proposer model (local rungs), start LiteLLM
               Claude Code proposer -> LiteLLM -> rung's model; writes 3 candidates
               each candidate scored on 256 held-out puzzles by the solver
               post-hook: stop all servers, free the GPUs
```

Legacy four-GPU harness split: `deepseek` solver on 4 GPUs; `qwen27b` solver
on 2, proposer on 2; `qwen4b` and `self` solver on 3, proposer on 1.

## Before you start

1. **Use your own API keys.** The course credits are per student and must not
   be shared. The DeepSeek rung bills to whoever's key is in `ladder/secrets.env`.
2. **Check the GPU spec string**: `sinfo -p GPU-shared -o "%P %G"`. The Slurm
   scripts request `h100-80`; change `--gpus` in `slurm/*.sbatch` if it differs.
3. **Check internet from compute nodes** (the DeepSeek rung calls an API from
   inside the job). Preflight tests this; if it fails, run the local rungs only.
4. Know your account: every `sbatch` below takes `-A <account>`. Check the
   balance with `projects`.

## The pipeline: three stages

| Stage | How | Size | Answers |
|---|---|---|---|
| 1. Tiny test | interactive, 1 hour | 1 training step on 16 puzzles, 1 proposal, scoring on 32 puzzles | does every stage run end to end? |
| 2. Smoke test | `sbatch`, up to 8 h; one arm is enough | real sizes, one cycle | what does a real cycle cost (GPU hours, dollars)? |
| 3. Real runs | `sbatch`, all arms, split across people | sized from stage 2 | the results |

Move to the next stage only when the current one passes. Stage 1 catches
crashes in minutes. Its timings are mostly startup and do not predict real
costs, which is why stage 2 exists.

**Stage 1, interactive:**

```bash
tmux new -s ladder                        # on the login node; survives a dropped connection
srun -A <account> -p GPU-shared --gpus=h100-80:4 -t 01:00:00 --pty bash
cd $PROJECT/whale-ladder
bash ladder/interactive_test.sh whale_self
```

It takes about 30-45 minutes and ends with a PASS/FAIL line per stage. It
starts fresh each time, so rerunning after a fix is safe. Then, still in the
same session if time remains, check the API rung:
`bash ladder/proposer_check.sh whale_deepseek`.

## Steps

```bash
# 1. Put the repo on PSC project storage and configure it
cd $PROJECT && git clone <this repo> whale-ladder && cd whale-ladder
cp ladder/secrets.env.example ladder/secrets.env     # add your keys
vi ladder/config.env    # FIREWORKS_DEEPSEEK_MODEL and DEEPSEEK_PRICE_* for the DeepSeek rung

# 2. Install on a compute allocation with internet access.
#    On PSC, select the compiler module before installation and future launches:
export LADDER_GCC_MODULE=gcc/13.3.1-p20240614
bash setup/install.sh

# 3. Stage 1: the interactive tiny test above. Then check each proposer rung
#    (about 10-30 min each; can also run inside the interactive session)
sbatch -A <account> slurm/proposer_check.sbatch whale_qwen4b
sbatch -A <account> slurm/proposer_check.sbatch whale_qwen27b
sbatch -A <account> slurm/proposer_check.sbatch whale_deepseek

# 4. Stage 2: smoke test (up to 8 h); one arm is enough to size the real runs
sbatch -A <account> slurm/smoke.sbatch whale_deepseek
sbatch -A <account> slurm/smoke.sbatch whale_self
```

Start with `whale_self`: it needs no internet or API key, and it exercises the
local proposer path and the trained-checkpoint handoff. Then run
`whale_deepseek` (after preflight confirms compute nodes have internet) and
`whale_qwen27b`.

## Running the arms across several people

Each arm is an independent run, so arms can go on different people's
allocations. The split we use:

| Person | Arms | Install |
|---|---|---|
| A | `whale_qwen27b` | full install (needs the 27B) |
| B | `whale_qwen4b`, `whale_self` | `SKIP_27B=1 bash setup/install.sh` |
| C | `whale_deepseek`, `rsft_only` | `SKIP_27B=1 bash setup/install.sh`, own API key |

For the arms to be comparable, everyone must run identical inputs:

1. **Same code:** the same commit of this repo, with no local edits to `ladder/profiles/`.
2. **Same weights:** `config.env` pins both models to exact Hugging Face revisions; nothing to do.
3. **Same puzzles:** the install builds them from a Lichess dataset that changes over time. So **B installs first**. B's install prints a data fingerprint; B puts it in `CHESS_DATA_FINGERPRINT` in `ladder/config.env`, pushes, and sends the three `.parquet` files to A and C. A and C set `CHESS_DATA_FROM` to the folder holding those files before running install. From then on, preflight refuses to run on different data.
4. **Same GPUs:** H100-80GB for everyone.

**Order:** B runs the `whale_self` smoke test first and alone: it needs no internet or API key and exercises the most code. A and C start once it passes.

Two jobs from one person may be submitted at the same time, even if Slurm puts them on the same node. Each job uses only its own GPUs, its own ports and its own Ray instance, and stops only its own processes.

## What to send back

- `slurm-ladder-smoke-<jobid>.out`
- `$PROJECT/whale-ladder-work/runs/<arm>-smoke-s42/report.md` (and `report.json`)
- for a proposer check: `$PROJECT/whale-ladder-work/runs/<arm>-check-s0/check_workdir/check_result.json`

A smoke run **passed** when `report.md` shows both phases, `proposer_sessions` ≥ 1
with 0 failed sessions, and at least one candidate with a success rate. The
"Extrapolated plan" section is the GPU-hour and dollar estimate for the full runs.

## Watching and stopping

```bash
squeue -u $USER
tail -f slurm-ladder-smoke-<jobid>.out
tail -f $PROJECT/whale-ladder-work/runs/<arm>-smoke-s42/logs/*.log
scancel <jobid>        # stops every server and Ray worker the job started
```

Check the API provider's dashboard after every DeepSeek run. Spending per run
is capped at `LADDER_MAX_USD` (default $25): the cap is checked before each
proposer session, so the last session can overshoot it slightly.

## Where things are written

| Path (under `$PROJECT/whale-ladder-work/`) | Contents |
|---|---|
| `runs/ckpt/<run>/` | checkpoints, `alternation.log`, verl logs |
| `runs/<run>/` | timing, proposer cost ledger, server logs, report |
| `WHALE/domains/chess_puzzles/meta_harness/runs/mh-<run>-round<N>/` | candidate harnesses, scores, proposer sessions |

Relaunching the same arm resumes: finished weight and harness phases are skipped.

## Changes from WHALE as released (commit 63faf4d)

WHALE's README says its launchers were verified only with stubbed training and
harness search. Running them for real needed these changes:

1. **Missing package.** The chess runner imports `autoharness_textarena`, which is
   not in the repo or on PyPI. `shim/` provides the client it uses.
2. **No solver server in the harness phase.** The release never serves the new
   checkpoint on the port its scoring config expects. `ladder/hooks/` merges the
   FSDP checkpoint and serves it; `patches/whale-ladder.patch` adds hook points
   to `run/lib/alternate.sh`.
3. **Fixed port 8044.** Ports are now per job, so jobs sharing a node don't collide.
4. **Proposer backend.** Claude Code is pointed at LiteLLM via
   `ANTHROPIC_BASE_URL`; the `--effort` flag (Anthropic-only) is not sent. The
   patch lets an empty `PROPOSER_EFFORT` mean "no flag".
5. **Install.** `pip install -e verl` from WHALE's docs fails for chess (no
   setup.py); dependencies are installed directly, without WHALE's `numpy<2` pin.
6. **Layout.** The paper used 16 H200s (4 trainer + 12 rollout); this runs on one
   4-GPU job (2 + 2).
7. **Proposer cost.** The cost ledger and dollar cap are added to `claude_wrapper.py`.

Also note:
- **Iteration count:** per the author (WHALE issue #2), `ROUND_MH_ITERS=5` in the launchers is a mistake; the paper's schedule uses 6.
- **Training algorithm:** the release leaves `CHESS_PUZZLE_ALGO=grpo` with RSFT enabled by override. That is what runs here; it is printed as `algo=` in the training log.

## Troubleshooting

### PSC runtime compatibility

Setup restores the missing chess `verl.tools` package from the Math domain in
the same pinned WHALE checkout, and restores `data/legacy_data.yaml` from that
release's generated trainer configuration. Conflicting local files are rejected.
Four runtime patches adapt vLLM expert imports, streamed tied-weight validation,
and the generation-pause API, and provide existing PyTorch padding helpers when
FlashAttention is absent. Padding fallback does not supply attention kernels.

The NCCL weight-transfer path needs CuPy matching PyTorch's CUDA runtime. Its
installer constrains installed packages while adding the missing dependency.
The kernel installer obtains matching precompiled kernels through vLLM's helper
and installs `causal-conv1d==1.7.0` from `setup/constraints/gpu-kernels.txt` with
build isolation and dependency replacement disabled. This is a new GPU-stage
requirement, separate from the captured November 2 CPU package inventory.
Its [upstream release](https://github.com/Dao-AILab/causal-conv1d/tree/v1.7.0)
supports CUDA 13 builds; compatibility with this project's exact stack remains
pending until GPU preflight passes. The installer and preflight both require
the compiled extension and check FP32/BF16 forward/backward against PyTorch.
An import alone does not establish execution compatibility or a speedup.
`ladder/config.env` selects Conda's C++ runtime and optionally loads the PSC GCC
module specified by `LADDER_GCC_MODULE`; persist that setting in your job environment
or site configuration so subsequent launches use the same compiler.

On the allocated GPU node, run `bash setup/preflight.sh whale_self tiny` before
the tiny pipeline. Preflight checks imports, declared dependencies, the actual
launcher configuration, compiler support, padding gradients, tied-weight loading,
PyTorch/CuPy buffer copies, and whether transfer buckets fit the largest tensor.
It does not establish collective-transfer correctness, full training memory fit,
or successful generated harnesses; those require the end-to-end tiny test.

The fixes were exercised during development on Python 3.11, PyTorch 2.13.0 with
CUDA 13, vLLM 0.32.0, Transformers 5.19.0, CuPy 14.2.0, and GCC 13.3.1. Those
GPU runs also contained separate two-GPU memory adaptations and recovery code.
This compatibility-only extraction still needs a clean installation and an
end-to-end run with the repository's original four-GPU profiles before it can
be considered independently validated. Installation retains the existing broad
dependency ranges and can resolve newer versions; record `pip-freeze.txt` and
avoid reinstalling into an experiment's active environment.

Dependency-free regression tests: `python3 -m unittest discover -s tests -v`.

### Runtime diagnostics

- **Trainer out of memory:** `h100` and `persistent-smoke` use the shared
  two-GPU training configuration with native CPU optimizer offload; the legacy
  `tiny`/`smoke` profiles use four GPUs. Check that the launcher matches the
  profile. The legacy `FSDP_OPTIM_OFFLOAD` flag alone did not prevent Adam
  initialization from exhausting GPU memory in development trials.
- **Ray hangs at startup:** too few CPUs for the agent workers. Lower `AGENT_NUM_WORKERS` in the profile.
- **Proposer check fails on tool calls:** check the vLLM tool-call / reasoning parser names for the model and set `TOOL_CALL_PARSER` / `REASONING_PARSER` in `config.env`.
- **Proposer check fails with a context error (small models):** lower `PROPOSER_MAX_MODEL_LEN` only if the model cannot serve it. Claude Code's system prompt plus the skill file is long, and a 4B failing here is itself a result: it is logged separately from bad edits.
- **Preflight "outbound internet" fails:** compute nodes have no internet. Run the local rungs; the DeepSeek rung needs a different setup.


## Shared two-GPU rollout/training validation (draft)

`ladder/hybrid_test.sh` is an opt-in one/two-step runner for two H100 80 GB GPUs,
24 CPU cores and 256 GiB host memory. The same two GPUs run independent vLLM
replicas during generation and FSDP2 workers during training. It selects WHALE's
existing `main_ppo` entrypoint in private launcher copies. The regular ladder
profiles and alternating driver retain their original behavior.

Defaults: 256 training puzzles x 8 attempts (2,048 rollouts per step), eight
agent workers, CUDA graphs (`ENFORCE_EAGER=false`), 75% inference memory, Triton
GDN prefill, native CPU offload, and one SFT epoch with a minibatch of 32 per
GPU (64 globally). Each training step saves weights and runs a small validation
of 16 test puzzles x 2 attempts. The saved checkpoint resumes model/dataloader
state; the upstream model+extra checkpoint does not preserve Adam state.

After installing this branch's patches, inside an existing two-H100 allocation:

```bash
export LADDER_ROOT=/path/to/your/whale-ladder-work
export LADDER_GCC_MODULE=gcc/13.3.1-p20240614
# Use separate, fresh output directories for composition and execution.
bash ladder/hybrid_test.sh "$LADDER_ROOT/review/shared-config" --dry-run
HYBRID_TRAINING_STEPS=1 bash ladder/hybrid_test.sh "$LADDER_ROOT/review/shared-step"
# Or evaluate 256 test puzzles x 8 attempts from a completed checkpoint:
HYBRID_MODE=eval HYBRID_SOURCE_CHECKPOINT=/path/to/global_step_1 \
  bash ladder/hybrid_test.sh "$LADDER_ROOT/review/shared-eval"
```

`--dry-run` prepares launcher/data files and composes Hydra configuration; it
starts no training or inference. Execution uses an existing allocation and
cleans up its own Ray processes; this runner does not submit or cancel jobs.
`HYBRID_AGENT_NUM_WORKERS` and `HYBRID_GPU_MEM_UTIL` remain explicit overrides
for matched comparisons. Use a fresh output directory for every setting.

Recorded development measurements are in `benchmarks/shared-two-gpu.json`.
On the same checkpoint and 2,048 evaluation rollouts, four versus eight workers
took 1,342.768 versus 1,064.366 seconds for generation and output processing,
with similar output-token totals. A subsequent training run generated 2,048
rollouts in 1,056.85 seconds and performed two SFT updates in 292.87 seconds.
The small eager/graph comparison used 128 rollouts and a single rollout GPU;
its speedup should not be extrapolated as a universal multiplier. The 75%
memory setting worked, but a matched 60% control was not completed.

This was a review extraction from development runs. It removed optional live
progress instrumentation and persistent-server integration, and made the
measured eight-worker/75% configuration the opt-in runner's defaults. Its exact
extracted revision still needs a GPU generation/update validation before
merging. It is not a complete harness-search or full research schedule.
The later candidate's Modal profile restores completion counters as documented
above; the historical extracted revision did not include them.

## Two-GPU candidate scoring and sleep/wake switching (opt-in)

`ladder/search_two_gpu.sh` runs a standalone harness-search phase from a saved
solver checkpoint. It uses two H100 80GB GPUs, a frozen Qwen3.5-4B proposer,
and the original 256-puzzle harness-search dataset. Use an idle allocation;
the development runs requested 24 CPU cores and 256 GiB host memory.

GPU 0 keeps one solver replica. GPU 1 alternates between a second solver replica
and the proposer using vLLM level-1 sleep/wake; both processes stay alive after
initialization. A loopback router distributes scoring requests between the
solver replicas, with capacity 128 requests per backend. It drains GPU 1 before
sleeping that solver, propagates HTTP failures without retrying, and records
request counters separately from WHALE's completed-puzzle counts.

The search runner scores the incoming baseline, proposes three harnesses per
iteration, and evaluates each usable candidate on 256 puzzles with one attempt
per puzzle. The next iteration receives evaluation feedback. It defaults to one iteration and
accepts 1–6; the historical switching validation completed two real iterations.
All servers use CUDA graphs and 75% inference memory. Proposing and scoring
are sequential; an overlap benchmark showed no improvement.

After installing this branch, with the same environment setup as above:

```bash
# Checkpoint must contain actor/ and data.pt. Output must not already exist.
bash ladder/search_two_gpu.sh "$LADDER_ROOT/review/search" /path/to/global_step_1 2

# Optional matched comparison: replay the same saved h1/h2/h3 candidates
# with restart, sleep/wake, and overlapped sleep/wake; then run two real searches.
SWITCH_MODE=benchmark SWITCH_REFERENCE_RUN=/path/to/previous/harness-run \
  bash ladder/search_two_gpu.sh "$LADDER_ROOT/review/switch-benchmark" /path/to/global_step_1
```

The checkpoint merger publishes `hf/` only after successful conversion and
validation, and marks it `.merge_complete`. An older unmarked merge is preserved
before replacement. The runner writes server logs, `timing.jsonl`, router/GPU
metrics, and `harness-run-dir`; `passed.json` requires every requested slot to
be recorded as evaluated or rejected. Evaluated candidates must have 256-puzzle
scores with the original 8,129-token assistant budget. Invalid or missing
candidates consume their slots; an entirely invalid iteration retains the
incumbent. Generated-module validation and candidate evaluation run in fresh
Python interpreters with private process groups, while the router and vLLM
servers remain owned by the parent. `LADDER_CANDIDATE_VALIDATION_TIMEOUT`
defaults to 30 seconds and `LADDER_CANDIDATE_SCORE_TIMEOUT` to 600 seconds per
candidate; both must be positive, finite numbers. A deadline produces
`rejected_timeout`; worker crashes, malformed results, and incomplete scores
produce `rejected_evaluation`. These candidates consume their requested slots
and cannot enter the frontier, summary scores, or success-threshold selection.
If all candidates fail, search retains the incumbent. Baseline h0 failure and
genuine server/HTTP infrastructure failures still stop the phase clearly.

Resource policy is applied separately to each fresh worker. Provisional defaults
are shown below; native-image calibration on the complete healthy 256-puzzle
workload is required before deployment, and the chosen values are recorded in
receipts.

| Setting | Default | Enforcement |
|---|---:|---|
| `LADDER_CANDIDATE_VALIDATION_CPU_SECONDS` | 10 | `RLIMIT_CPU` soft seconds; hard limit one second later |
| `LADDER_CANDIDATE_SCORE_CPU_SECONDS` | 120 | Same, for scoring workers |
| `LADDER_CANDIDATE_AS_BYTES` | 34359738368 (32 GiB) | Linux hard `RLIMIT_AS` virtual address-space ceiling |
| `LADDER_CANDIDATE_RSS_BYTES` | 8589934592 (8 GiB) | Linux worker RSS sampled every 50 ms |
| `LADDER_CANDIDATE_OUTPUT_BYTES` | 16777216 (16 MiB) | Parent bounds combined stdout/stderr capture |

These settings require positive integers. Local CPU time includes worker imports,
Python evaluation threads, parsing, and JSON work. Remote GPU inference and HTTP
waiting do not consume this CPU budget; existing wall and inference deadlines
still apply. CPU accounting covers the worker process, not a separate per-hook
budget. BLAS, OpenMP, and NumExpr thread settings are set to one only in the
worker; Python evaluation concurrency and shared-server settings are retained.

Linux address-space limits bound allocations and mappings, rather than resident
memory. The RSS watchdog samples the worker process and may observe an overshoot
between samples. Descendants inherit per-process hard limits, and cleanup kills
the complete owned group; neither CPU nor RSS is an aggregate process-tree
budget. This containment is not a comprehensive security sandbox. On non-Linux
hosts, address-space and RSS enforcement are recorded as unavailable; the
Linux-only memory regressions must pass in the actual image before recovery.

Confirmed CPU-limit termination (`SIGXCPU`), sampled RSS excess, `MemoryError`,
output excess, and oversized JSON artifacts produce `rejected_resource_limit`
with a measured trigger. An unexplained `SIGKILL` remains `rejected_evaluation`.
The parent reads at most 1 MiB plus an oversize sentinel from any worker result,
score, or applied-policy JSON artifact. Captured `worker.log` never grows beyond
the output cap. Limit setup or watchdog setup failures stop the phase explicitly;
they cannot silently consume all candidate slots.

Each evidence directory contains the requested policy in `request.json`, an
`applied-policy.json` receipt with actual kernel limits, and a structured outcome.
Outcomes and rejection rows retain `resource_policy`, `applied_policy`, `resource`
trigger details, and `usage`: local CPU seconds, latest/peak worker RSS, Linux
VmPeak (`peak_virtual_bytes`), and observed/captured output bytes. Successful
workers report usage too. On killed workers, Linux CPU/RSS/VmPeak observations
are the latest parent samples. Earlier evidence and receipts remain intact.

Scores are staged outside the scored log tree, checked for complete expected
evaluations and finite metrics, then published as complete candidate folders.
Worker logs, structured outcomes, and stale/partial rejected scores are retained
in the adjacent `*-candidate-evidence/` tree; the patched WHALE loop also uses
`rejected-score-evidence/` for legacy scoring failures. Candidate sources are
preserved. Cleanup signals only subprocess groups
started by this invocation; it does not submit or cancel an allocation.

A resumed experiment preserves completed phase receipts and checkpoints, moves
unfinished search evidence aside, and reruns that search with unchanged incoming
paths. Each new controller invocation writes its own `provenance-*.json` with
the current source hashes. Resumed results therefore carry repair provenance;
old receipts continue to describe the code that originally produced them. The
resource-policy recovery is explicitly annotated as resuming at cycle 4 harness
search; it is not represented as an uninterrupted original-evaluator run.

`benchmarks/two-gpu-search.json` records the historical comparison: the same
three-candidate round, including switching, took 559.71 seconds with server
restarts and 393.70 seconds with sleep/wake. Each switch fell from approximately
64–72 seconds to less than one second. These measurements exclude initial model
startup and proposing, and do not establish a matched one-GPU/two-GPU speedup.
Both cycle lifecycle modes already use this within-search sleep/wake behavior.
The incremental cross-cycle benefit is not yet measured: the November 2 trial
spent 314.38 seconds starting and checking three servers, but timed out before
completing the next checkpoint refresh. Persistence aims to replace repeated
startup with park/reload/checksum work; a complete matched run is needed to
measure net savings.

The historical timings above do not validate this combined candidate on H100s.
PR4 records invalid Python and missing harness functions as rejected proposals;
it does not repair them. Cross-cycle server persistence and checkpoint reload
are available through the separate `persistent-smoke` profile described above.
GPU validation of the combined candidate remains pending.
