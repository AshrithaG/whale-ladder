"""Read live Stampede3 progress or export an already completed experiment."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import sys
import tarfile
from tempfile import NamedTemporaryFile
import time

from run_state import phase_passed, read_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "setup"))
from ladder_rollout_progress import aggregate


def read_text(path):
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        return ""


def bar(completed, total, width=16):
    filled = min(width, int(completed * width / total)) if total else 0
    return "#" * filled + "-" * (width - filled)


def progress_line(directory):
    counts = aggregate(directory)
    total = counts.get("batch_total")
    if not total:
        return None
    completed = counts["completed"]
    errors = counts["failed"] + counts["cancelled"]
    updated = datetime.fromisoformat(counts["updated_utc"])
    age = max(0, int((datetime.now(timezone.utc) - updated).total_seconds()))
    return f"[{bar(completed, total)}] {completed:,}/{total:,} completed, {errors} failed/cancelled, updated {age}s ago"


def snapshot(state, control, comparison):
    plan = read_json(state / "cycle-plan.json") or {}
    total = plan.get("cycles", 10)
    # A completed Modal run can be staged without its individual training directories.
    complete = total if phase_passed(state) else sum(
        phase_passed(state / f"c{i}-train") and phase_passed(state / f"whale_self-c{i}-search")
        for i in range(1, total + 1)
    )
    lines = [f"whale_self [{bar(complete, total)}] {complete}/{total} cycles",
             read_text(control / "stage") or "Waiting for launcher"]
    status = read_text(state / "status")
    phase = read_json(state / "current-phase.json") or {}
    phase_name = phase.get("phase", "")
    if status:
        lines.append(status)
    if phase_name:
        elapsed = (phase.get("ended_unix") or time.time()) - phase["started_unix"]
        lines.append(f"{phase_name}: {phase.get('status', 'unknown')} · {max(0, int(elapsed / 60))} min")
    if phase.get("status") == "running":
        if phase_name == "final-test" or re.fullmatch(r"c\d+-train", phase_name):
            value = progress_line(state / phase_name / "rollout-progress")
            if value:
                lines.append(value)
        match = re.fullmatch(r"c(\d+)-search", phase_name)
        if match:
            search = state / f"whale_self-c{match.group(1)}-search"
            harness_run = read_text(search / "harness-run-dir")
            search_status = read_text(search / "status")
            if search_status:
                lines.append(search_status)
            if harness_run:
                root = Path(harness_run)
                counters = [*root.glob("logs/**/rollout-progress"),
                            *root.glob("logs-candidate-evidence/*/scores/**/rollout-progress")]
                visible = []
                for counter in counters:
                    try:
                        visible.append((counter.stat().st_mtime_ns, counter))
                    except FileNotFoundError:  # The scorer just published this directory.
                        continue
                if visible:
                    _, counter = max(visible)
                    value = progress_line(counter)
                    if value:
                        lines.append(f"{'/'.join(counter.parts[-4:-1])}: {value}")
    end = read_text(control / "deadline")
    if end.isdecimal():
        remaining = max(0, int(int(end) - time.time()))
        lines.append(f"Allocation remaining: {remaining // 3600}h {(remaining // 60) % 60:02d}m")
    extra = read_text(comparison / "status")
    if extra:
        lines.append(f"Checkpoint comparison: {extra}")
    confirmation_status = read_text(comparison.with_name("holdout-confirmation") / "status")
    if confirmation_status:
        lines.append(f"Holdout confirmation: {confirmation_status}")
    return "\n".join(lines)


def chart_metrics(result):
    rows = []
    for cycle in result["cycles"]:
        correct = sum(step["successful"] for step in cycle["steps"])
        attempts = sum(step["rollouts"] for step in cycle["steps"])
        if not attempts or not cycle["train_passed"]:
            raise ValueError(f"Training result incomplete for cycle {cycle['cycle']}")
        rows.append((cycle["cycle"], correct, attempts, correct / attempts))
    final = result["final_test"]
    if final["rollouts"] != 2048:
        raise ValueError("Expected 2,048 final evaluation attempts")
    scores = final["scores"]
    for source in ("all", "chess-puzzle-v0"):
        prefix = f"val-core/{source}/acc/"
        mean, best = scores.get(prefix + "mean@8"), scores.get(prefix + "best@8/mean")
        if mean is not None and best is not None:
            return rows, mean, best
    raise ValueError("Final evaluation lacks mean@8 and best@8 metrics")


def plot(destination, rows, mean, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axis = plt.subplots(figsize=(10, 4.8), layout="constrained")
    cycles = [row[0] for row in rows]
    axis.plot(cycles, [row[3] for row in rows], "o-", color="#2166ac", label="Training attempts solved")
    final_x = cycles[-1] + 1
    ticks, labels = cycles.copy(), [str(cycle) for cycle in cycles]
    heights = [r[3] for r in rows]
    if mean is not None and best is not None:
        axis.scatter([final_x], [mean], color="#008053", marker="*", s=180, label=f"Final mean@8 · {mean:.1%}")
        axis.scatter([final_x], [best], color="#ba5e10", marker="D", s=65, label=f"Final best@8 · {best:.1%}")
        ticks.append(final_x)
        labels.append("Final test")
        heights.extend([mean, best])
    axis.set_xticks(ticks, labels)
    axis.set(xlabel="Cycle", ylabel="Solve rate", ylim=(0, max(0.1, max(heights) * 1.19)))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", alpha=0.3)
    axis.legend(loc="upper left")
    title = "Krill — WHALE self proposer"
    axis.set_title(title if mean is not None else title + " (partial training results)", loc="left", fontweight="bold")
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"whale-self.{extension}", dpi=220)
    plt.close(fig)


def archive(path, files, *, compress=True):
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with tarfile.open(temporary, "w:gz" if compress else "w") as bundle:
            for source, name in files:
                bundle.add(source, arcname=name)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, headers, rows):
    stream = NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def percent(fraction):
    return None if fraction is None else round(100 * fraction, 6)


def export_comparison(comparison, destination):
    source = comparison / "results.json"
    result = read_json(source)
    plan = result["plan"]
    incumbent = result["incumbent_solve_rate"]
    summary, slots = [], []
    for label, condition in result["conditions"].items():
        scored = [row["solve_rate"] for row in condition["slots"] if row["status"] == "evaluated"]
        mean = sum(scored) / len(scored) if scored else None
        summary.append((label, condition["requested"], condition["valid"], condition["evaluated"],
                        plan["grading_puzzles"], plan["attempts_per_puzzle"], result.get("incumbent_solved_puzzles"),
                        percent(incumbent),
                        percent(mean), percent(max(scored, default=None)),
                        percent(condition["mean_gain_of_evaluated"]), percent(condition["best_gain_of_evaluated"])))
        for row in condition["slots"]:
            slots.append((label, row["session"], row["harness"], row["status"], row.get("solved_puzzles"),
                          row.get("evaluated_puzzles"), percent(row.get("solve_rate")), percent(row.get("gain")),
                          row.get("reason"), row.get("harness_sha256")))

    json_name = "checkpoint-comparison.json"
    summary_name = "checkpoint-comparison-summary.csv"
    slots_name = "checkpoint-comparison-slots.csv"
    write_csv(destination / summary_name, [
        "proposer", "requested_slots", "valid_proposals", "evaluated_proposals", "grading_puzzles",
        "attempts_per_puzzle", "incumbent_solved_puzzles", "incumbent_solve_percent", "mean_evaluated_solve_percent",
        "best_evaluated_solve_percent", "mean_evaluated_gain_pp", "best_evaluated_gain_pp",
    ], summary)
    write_csv(destination / slots_name, [
        "proposer", "session", "candidate", "status", "solved_puzzles", "evaluated_puzzles", "solve_percent",
        "gain_pp", "reason", "harness_sha256",
    ], slots)
    shutil.copy2(source, destination / json_name)
    return [json_name, summary_name, slots_name]


def export_report(state, comparison, destination, result):
    rows, mean, best = chart_metrics(result)
    destination.mkdir(parents=True, exist_ok=True)
    names = ["results.json", "cycle-plan.json", "timing-report.json", "final-harness.py"]
    for name in names:
        shutil.copy2(state / name, destination / name)
    provenance = destination / "provenance"
    provenance.mkdir(exist_ok=True)
    for source in state.glob("provenance-*.json"):
        shutil.copy2(source, provenance / source.name)
    with (destination / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cycle", "successful_training_attempts", "training_attempts", "training_solve_rate",
                         "final_mean_at_8", "final_best_at_8"])
        writer.writerows((*row, "", "") for row in rows)
        writer.writerow(["final", "", "", "", mean, best])
    plot(destination, rows, mean, best)
    names += ["metrics.csv", "whale-self.png", "whale-self.pdf", "provenance"]
    if phase_passed(comparison):
        names.extend(export_comparison(comparison, destination))
    package = destination / "whale-self-report.tar.gz"
    archive(package, [(destination / name, name) for name in names])
    print(package)


def export(state, comparison, destination, checkpoint):
    result = read_json(state / "results.json")
    if phase_passed(state) and result is not None and not result["problems"]:
        export_report(state, comparison, destination, result)
    elif checkpoint is None:
        raise ValueError("The main experiment has not published a passing result yet")

    if checkpoint is not None:
        training = state / f"c{checkpoint}-train"
        if checkpoint < 1 or not phase_passed(training):
            raise ValueError(f"No verified training checkpoint for cycle {checkpoint}")
        plan = read_json(state / "cycle-plan.json")
        model = training / "checkpoints" / state.name / f"global_step_{checkpoint * plan['steps_per_cycle']}"
        if not (model / "actor").is_dir() or not (model / "data.pt").is_file():
            raise ValueError(f"Incomplete checkpoint: {model}")
        destination.mkdir(parents=True, exist_ok=True)
        package = destination / f"cycle-{checkpoint}-checkpoint.tar"
        archive(package, [(model, model.name)], compress=False)
        print(package)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "export"))
    for name in ("state", "control", "comparison", "artifacts"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--checkpoint", type=int)
    args = parser.parse_args()
    if args.action == "export":
        export(args.state, args.comparison, args.artifacts, args.checkpoint)
        return
    try:
        while True:
            if args.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(snapshot(args.state, args.control, args.comparison), flush=True)
            if not args.watch:
                return
            time.sleep(10)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
