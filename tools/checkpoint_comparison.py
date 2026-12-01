"""Compare the base and final 4B as proposers using one fixed grading setup."""

import argparse
import os
from pathlib import Path
import re
import signal
import sys
import time

from cycle_controller import command, set_aside, sha
from persistent_search import PersistentSearch, checkpoint_signature
from run_state import phase_passed, read_json, write_json

CONDITIONS = {"base": "whale_qwen4b", "trained": "whale_self"}
SESSIONS = 2
SKIP_TEST_ROWS = 16  # Intermediate training validation uses the first 16 rows.


def require_time(stage):
    deadline = os.environ.get("LADDER_PHASE_DEADLINE_UNIX")
    if deadline and time.time() >= int(deadline):
        raise RuntimeError(f"Allocation reserve reached before {stage}; rerun the same command on the next allocation")


def status(out, message, label="checkpoint comparison"):
    temporary = out / ".status"
    temporary.write_text(message + "\n")
    temporary.replace(out / "status")
    print(f"[{label}] {message}", flush=True)


def comparison_inputs(state, domain):
    if not phase_passed(state):
        raise ValueError("Finish whale_self before comparing its final checkpoint")
    plan = read_json(state / "cycle-plan.json")
    last = plan["cycles"]
    raw = state / f"c{last}-train/checkpoints" / state.name / f"global_step_{last * plan['steps_per_cycle']}"
    checkpoint_signature(raw / "hf")
    first_search = state / "whale_self-c1-search"
    if not phase_passed(first_search):
        raise ValueError("Missing the verified cycle 1 search")
    context = Path((first_search / "harness-run-dir").read_text().strip())
    incumbent = (context / "logs/accepted_harness.txt").read_text().strip()
    if not re.fullmatch(r"h[0-9]+", incumbent):
        raise ValueError(f"Invalid incumbent name: {incumbent}")
    baseline = context / "harnesses" / incumbent / "harness.py"
    baseline_sha = sha(baseline)
    first_result = read_json(state / "results.json")["cycles"][0]["search"]
    if incumbent != first_result["accepted"] or baseline_sha[:12] != first_result["accepted_harness"]:
        raise ValueError("Staged context does not contain the cycle-1 winning harness")
    test = domain / "data/chess_puzzle/lichess_puzzles_test_256.parquet"
    final_search = state / f"whale_self-c{last}-search"
    if not phase_passed(final_search):
        raise ValueError("Missing the verified final search")
    digest = read_json(final_search / "passed.json")["solver_weight_digest"]
    if (os.environ["WEAK_PROPOSER_MODEL"], os.environ["WEAK_PROPOSER_REVISION"]) != (
            plan["solver"], plan["solver_revision"]):
        raise ValueError("Base proposer must use the original solver revision")
    return {
        "conditions": CONDITIONS, "sessions_per_condition": SESSIONS, "slots_per_session": plan["proposals"],
        "base_model": plan["solver"], "base_model_revision": plan["solver_revision"],
        "context": str(context), "fixed_solver_and_trained_proposer": str(raw),
        "fixed_solver_weight_digest": digest, "incumbent": str(baseline), "incumbent_sha256": baseline_sha,
        "source_test_sha256": sha(test), "source_test": str(test), "skip_test_rows": SKIP_TEST_ROWS,
        "grading_puzzles": 256 - SKIP_TEST_ROWS, "attempts_per_puzzle": 1,
    }


def slots(out, label, plan):
    group = out / label
    summary = read_json(group / "format_check/format_check.json")
    sessions = summary["sessions"]
    if [row["session"] for row in sessions] != list(range(1, plan["sessions_per_condition"] + 1)):
        raise ValueError(f"Invalid session count for {label}")
    for row in sessions:
        # An unsuccessful CLI call which never reached the model cannot supply
        # evidence about its ability to propose a harness. Completed model
        # calls may genuinely return zero candidates, which consumes the slots.
        if (row.get("exit_code", 0) not in (0, 124) and not row["valid"] and not row.get("tool_calls")
                and not (row.get("tokens") or {}).get("output_tokens")):
            raise RuntimeError(f"{label} session {row['session']} failed before any model output "
                               f"(CLI exit {row['exit_code']}); inspect {group / 'logs'}")
        names, valid = row["slots"], set(row["valid"])
        if (len(names) != plan["slots_per_session"] or len(names) != len(set(names))
                or not all(re.fullmatch(r"h[0-9]+", name) for name in names) or not valid <= set(names)):
            raise ValueError(f"Invalid requested or returned slots for {label}")
        invalid = {item["harness"]: item["reason"] for item in row["invalid"]}
        for name in names:
            path = group / f"format_check/session{row['session']}/harnesses" / name / "harness.py"
            reason = None if name in valid else invalid.get(name, "no candidate returned")
            yield row["session"], name, path, reason


def generate(home, out, label, arm, plan):
    group = out / label
    if phase_passed(group):
        return
    require_time(f"{label} proposal generation")
    status(out, f"generating {label} proposals ({SESSIONS} sessions)")
    set_aside(group)
    env = dict(os.environ, LADDER_FORMAT_OUT=str(group), LADDER_FORMAT_CONTAINMENT="1",
               CHESS_PUZZLE_PROPOSER_RETRIES="1")
    command(["bash", str(home / "ladder/proposer_format_check.sh"), arm, os.environ["PROFILE"], plan["context"],
             str(SESSIONS), str(Path(plan["fixed_solver_and_trained_proposer"]) / "hf")], env)
    list(slots(out, label, plan))  # Verify the recorded slot budget before allowing reuse.
    write_json(group / "passed.json", {"passed": True})


def scoring_config(home, domain, out, plan):
    import pyarrow.parquet as pq

    grader = out / "grader"
    grader.mkdir(exist_ok=True)
    data = grader / "grade.parquet"
    table = pq.read_table(plan["source_test"]).slice(plan["skip_test_rows"])
    if table.num_rows != plan["grading_puzzles"]:
        raise ValueError(f"Expected {plan['grading_puzzles']} grading puzzles, got {table.num_rows}")
    pq.write_table(table, data)
    write_grading_config(home, domain, out, plan["fixed_solver_and_trained_proposer"], data, table.num_rows)


def write_grading_config(home, domain, out, checkpoint, data, count):
    grader = out / "grader"
    grader.mkdir(exist_ok=True)
    config = grader / "config.json"
    os.environ.update(PROPOSER_BACKEND="none", SWITCH_OUT=str(grader), SWITCH_CONFIG=str(config),
                      SWITCH_CHECKPOINT=str(checkpoint), LADDER_MH_LIMIT=str(count))
    command([sys.executable, str(home / "tools/make_mh_config.py"),
             str(domain / "meta_harness/config-chess-puzzle.json"), str(config)])
    value = read_json(config)
    value["task_profiles"]["mh_val"]["dataset_path"] = str(data)
    write_json(config, value)


def evaluate(engine, sweep, directory, name, path):
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "outcome.json"
    saved = read_json(marker)
    checksum = sha(path)
    if saved is not None:
        if saved["harness_sha256"] != checksum:
            raise ValueError(f"Candidate changed after evaluation: {path}")
        if saved["status"] != "evaluated" or "solved_puzzles" in saved:
            return saved
        # Upgrade a previous version's saved score using its original grader log.
        if not any((directory / "logs/mh_val" / name).glob("*/val.json")):
            return saved
        outcome = saved
    else:
        require_time(f"scoring {directory.name}")
        result, = engine.score(sweep, engine.config, [(name, path)], directory / "logs")
        outcome = {"status": result["status"], "harness_sha256": checksum}
        if result["status"] != "evaluated":
            outcome["reason"] = result.get("reason")
    if outcome["status"] == "evaluated":
        score_file, = (directory / "logs/mh_val" / name).glob("*/val.json")
        score = read_json(score_file)
        outcome.update(solve_rate=score["success_rate"], solved_puzzles=score["solved_examples"],
                       evaluated_puzzles=score["num_examples"])
    write_json(marker, outcome)
    return outcome


def grade(out, plan, engine, sweep):
    directory = out / "scores"
    baseline = evaluate(engine, sweep, directory / "incumbent", "h0", Path(plan["incumbent"]))
    baseline_rate = baseline["solve_rate"]
    result = {"plan": plan, "incumbent_solve_rate": baseline_rate,
              "incumbent_solved_puzzles": baseline.get("solved_puzzles"), "conditions": {}}
    total = SESSIONS * plan["slots_per_session"]
    for label in CONDITIONS:
        rows = []
        for session, name, path, reason in slots(out, label, plan):
            status(out, f"{label} slot {len(rows) + 1}/{total}")
            if reason is None:
                location = directory / label / f"session{session}" / name
                outcome = evaluate(engine, sweep, location, name, path)
            else:
                outcome = {"status": "invalid", "reason": reason}
            if "solve_rate" in outcome:
                outcome = dict(outcome, gain=outcome["solve_rate"] - baseline_rate)
            rows.append(dict(outcome, session=session, harness=name))
        gains = [row["gain"] for row in rows if row["status"] == "evaluated"]
        result["conditions"][label] = {
            "requested": total, "valid": sum(row["status"] != "invalid" for row in rows),
            "evaluated": len(gains), "mean_gain_of_evaluated": sum(gains) / len(gains) if gains else None,
            "best_gain_of_evaluated": max(gains, default=None), "slots": rows,
        }
    return result


def run(state, out):
    home, domain = Path(os.environ["LADDER_HOME"]), Path(os.environ["DOMAIN_DIR"])
    plan = comparison_inputs(state, domain)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "plan.json"
    if marker.exists() and read_json(marker) != plan:
        raise ValueError("Saved comparison uses different inputs")
    if not marker.exists():
        write_json(marker, plan)
    if phase_passed(out):
        status(out, "already complete")
        return
    for label, arm in CONDITIONS.items():
        generate(home, out, label, arm, plan)
    require_time("starting the fixed grader")
    status(out, "starting the fixed 4B grader")
    scoring_config(home, domain, out, plan)
    os.chdir(domain)
    from meta_harness.meta_harness_chess_puzzle import run_sweep

    engine = PersistentSearch()
    try:
        engine.initialize()
        if engine.digest != plan["fixed_solver_weight_digest"]:
            raise ValueError("Fixed grader weights differ from the final whale_self solver")
        results = grade(out, plan, engine, run_sweep)
    finally:
        engine.close()
    write_json(out / "results.json", results)
    write_json(out / "passed.json", {"passed": True})
    status(out, "complete")


def interrupted(signum, _):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    run(args.state.resolve(), args.out.resolve())
