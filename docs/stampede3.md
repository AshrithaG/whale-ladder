# WHALE self on Stampede3

The full run matches the DeepSeek schedule with seed 42, 10 cycles, one RSFT update per cycle on 256 puzzles × 8 attempts, two search iterations with three candidate slots each, and a final 256 × 8 test. WHALE self uses the freshly trained 4B checkpoint to propose in each cycle. The Stampede3 launcher uses two H100s on a whole-node allocation to match the training and scoring layout.

## On the login node

Set up GitHub SSH access with a key belonging to your own GitHub account. Test it with `ssh -T git@github.com`. Then clone the course team branch and start a tmux session before joining the queue.

```bash
mkdir -p "$WORK/krill"
git clone --branch yubo/stampede3-whale-self git@github.com:AshrithaG/whale-ladder.git "$WORK/krill/whale-ladder"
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
