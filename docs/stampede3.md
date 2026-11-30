# WHALE self on Stampede3

The full run matches the DeepSeek schedule with seed 42, 10 cycles, one RSFT update per cycle on 256 puzzles × 8 attempts, two search iterations with three candidate slots each, and a final 256 × 8 test. WHALE self uses the freshly trained 4B checkpoint to propose in each cycle. The Stampede3 launcher uses two H100s on a whole-node allocation to match the training and scoring layout.

## Run only the checkpoint comparison after Modal training

The completed Modal run provides the cycle-10 model and the cycle-1 search feedback. The proposed experiment compares the original 4B and the trained 4B on the same feedback. The frozen cycle-10 solver grades the incumbent and eligible proposals on 240 puzzles with one attempt each.

### While the H100 job is pending

Use a second window in the existing `krill` tmux session on `login2`. Once the updated branch is on GitHub, update the HTTPS checkout already at `$WORK/krill/whale-ladder`.

```bash
cd "$WORK/krill/whale-ladder"
git switch yubo/stampede3-whale-self
git pull --ff-only
```

Install the transfer client once. The TACC `python` module provides Conda. The client uses its own environment under `$WORK`. If authentication is needed, open the printed URL on your laptop and select the Modal workspace holding Yubo’s run (`yuboc`, environment `main`).

```bash
module load python
client="$WORK/krill/modal-client"
if [[ ! -x "$client/bin/python" ]]; then
  CONDA_PKGS_DIRS="$SCRATCH/krill/cache/conda-pkgs" conda create -y -p "$client" --override-channels -c conda-forge python=3.11 pip
fi
"$client/bin/python" -m pip install --no-cache-dir 'modal==1.6.3'
"$client/bin/modal" token info || "$client/bin/modal" token new
"$client/bin/python" tools/stage_modal_comparison.py
```

Wait for `Comparison inputs ready`. The client downloads about 10.48 GB directly from the Modal results Volume to Stampede3 scratch. It preserves the full model directory, rewrites the cycle-1 feedback path for TACC, and verifies the model layout, receipts and harness hashes before publishing the run directory. Repeat the same staging command after an interrupted transfer. Completed files are reused; the active file starts again. To recheck the inputs offline, run `"$client/bin/python" tools/stage_modal_comparison.py --check`.

**Optional CPU preparation.** With time before the H100 start, use a CPU allocation for package installation, base weights and the matched puzzle splits. After the transfer succeeds, this command submits a separate CPU job against Yubo’s allocation. It is optional and uses TACC SUs.

```bash
sbatch -A TG-CIS262077 -p skx-dev -N 1 -n 1 -t 02:00:00 \
  -J krill-prepare -o "$WORK/krill/prepare-%j.log" \
  --wrap='bash -l "$WORK/krill/whale-ladder/ladder/run_stampede3_self.sh" prepare'
```

The preparation log ends with `CPU preparation complete`. The CPU job and the H100 launcher share the same environment and lock. If the CPU job is still running when H100 starts, wait for it to exit before running the command below. If you skip the CPU job, the H100 launcher installs the environment during the allocation.

### In the H100 compute shell

```bash
cd "$WORK/krill/whale-ladder"
bash ladder/run_stampede3_self.sh compare
```

The launcher checks the node and driver, prepares vLLM kernels, verifies the inference environment, then generates and grades proposals. From the other tmux window, use `bash ladder/run_stampede3_self.sh status --watch` in the checkout. At the 30-minute walltime reserve the comparison stops starting new groups or scores. On a later H100 allocation repeat `compare` with the same checkout and scratch paths. Each completed two-session proposer group and each completed candidate score can be reused.

After a successful run, open these files in `$WORK/krill/artifacts/whale-self-s42/`.

| File | Contents |
| --- | --- |
| `checkpoint-comparison-summary.csv` | One row each for the base and trained proposer. Reports requested, valid and evaluated counts, incumbent score, mean and best scores of evaluated candidates, and gains in percentage points. |
| `checkpoint-comparison-slots.csv` | All 12 slots, with status, rejection reason when available, and puzzle counts, scores and gains when measured. |
| `checkpoint-comparison.json` | Full experiment plan, incumbent result and both sets of candidate outcomes. |

## Start a fresh training run on the login node

For a fresh checkout, clone the course team branch and start a tmux session before joining the queue.

```bash
mkdir -p "$WORK/krill"
git clone --branch yubo/stampede3-whale-self https://github.com/AshrithaG/whale-ladder.git "$WORK/krill/whale-ladder"
hostname -f
tmux new -As krill
```

Inside tmux, use `qlimits` to check the live `h100` walltime and use your TACC project name for `-A`. At the November 3 published rate of 8 SUs per node-hour, a full 48 hours costs 384 SUs. [Stampede3 queues](https://docs.tacc.utexas.edu/hpc/3stampede/running/) · [H100 rate update](https://tacc.utexas.edu/news/user-updates/107646/) · [TACC idev guide](https://docs.tacc.utexas.edu/software/idev/)

```bash
qlimits
/usr/local/etc/taccinfo
export STAMPEDE_ACCOUNT='your-tacc-project'
idev -A "$STAMPEDE_ACCOUNT" -p h100 -N 1 -n 1 -t 48:00:00
```

Detach with `Ctrl-b`, then `d`. After reconnecting to the same login host, run `tmux attach -t krill`. `exit` from the compute shell releases the interactive allocation.

## On the H100 node

```bash
cd "$WORK/krill/whale-ladder"
bash ladder/run_stampede3_self.sh all
```

`all` verifies the chess data, CUDA and compiler, runs a real NCCL and training preflight and checks the local proposer's Write tool. It then runs WHALE self and publishes its report before starting the checkpoint comparison. The setup fetches the pinned WHALE source, Qwen weights and chess data. If the generated data hash differs, obtain the three prepared `.parquet` files from the team and point the next invocation at them. The required hash is `91c2fe70efad772c`.

```bash
CHESS_DATA_FROM="$WORK/krill/team-chess-data" bash ladder/run_stampede3_self.sh all
```

The second experiment gives the original 4B and the last WHALE self 4B the same completed cycle 1 search feedback, two sessions and six slots apiece. The final WHALE self checkpoint scores both sets and the cycle 1 incumbent on the same 240 test puzzles at one attempt per puzzle. These are rows 17–256 of the main test split, excluding the 16 rows used during training checks. The comparison records invalid slots, grading failures and candidate gains over the incumbent. With one feedback snapshot and six slots per model, report it as a pilot. The main 256 × 8 test remains a separate measurement.

## Progress and resuming

In a second terminal on the login node:

```bash
cd "$WORK/krill/whale-ladder"
bash ladder/run_stampede3_self.sh status --watch
```

The status view shows the completed cycle count, the active phase, available rollout counters and remaining allocation time. Each launcher attempt logs to `$SCRATCH/krill/whale-self-s42/stampede3/job-*/console.log`.

If the allocation expires, request the next one and run the same `all` command with the same `$SCRATCH` root. Completed training and search phases are reused. The interrupted phase is moved aside and repeated. The comparison reuses completed proposal batches and individual candidate scores. If only the comparison remains, `bash ladder/run_stampede3_self.sh compare` skips the main run. `all` defers starting the comparison when fewer than three hours remain. The run refuses to start a new training, search or grading phase in the last 30 minutes.

## Results and storage

| Location | Content |
|---|---|
| `$WORK/krill/whale-ladder` | Git checkout |
| `$WORK/krill/hf-cache` | Downloaded model weights |
| `$SCRATCH/krill/whale-self-s42` | Environment, raw logs, phase receipts and checkpoints |
| `$WORK/krill/artifacts/whale-self-s42` | `whale-self-report.tar.gz`, plot in PNG/PDF, metrics CSV, detailed JSON and final harness |

The main report is written as soon as the final test finishes and refreshed when the comparison completes. Export again from the login node after the launcher exits. Add `--checkpoint 10` to export the cycle 10 checkpoint as a separate large tar file. During a pause, `--checkpoint N` also works for an earlier completed training phase. Copy the report to your laptop with `scp`, using `echo "$WORK"` on Stampede3 to obtain the full remote path.

```bash
bash ladder/run_stampede3_self.sh export
bash ladder/run_stampede3_self.sh export --checkpoint 10
```

Stampede3 may purge scratch files after 10 days of inactivity. Copy results and any checkpoint you intend to keep to durable storage. [Stampede3 storage policy](https://docs.tacc.utexas.edu/hpc/3stampede/files/)
