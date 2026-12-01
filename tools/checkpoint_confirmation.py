"""Score three preselected chess harnesses on an independent 256-puzzle holdout."""

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import signal

from checkpoint_comparison import comparison_inputs, evaluate, interrupted, require_time, status, write_grading_config
from checkpoint_holdout_data import prepare_holdout
from cycle_controller import set_aside, sha
from persistent_search import PersistentSearch
from run_state import phase_passed, read_json, write_json


SEED = 42
PUZZLES = 256
PILOT_PUZZLES = 240
# These programs and solver were fixed from the completed pilot before sampling the new holdout.
SOLVER_DIGEST = "0af3e62babbc27d8b0b66bf73fc79719bbcda8c73f796824d9cf54db18881193"
LOCKED = {
    "incumbent": ("h6", 20, "7f30ebd654f227376002b2c3502bcc118760107c8d20260a2cf5bfad5857c4d0"),
    "base": ("h7", 16, "f0b01216d519e1ef78dd34511b37087c8b5689f702e6110197ae28d9cd99d25b"),
    "trained": ("h9", 31, "6cf4076193df949c7f4a2cac03a391579583fd2faf8c9e2ff2d796e984a0c102"),
}


def locked_harnesses(pilot, original_plan):
    if not phase_passed(pilot):
        raise ValueError(f"Checkpoint comparison is incomplete: {pilot}")
    result = read_json(pilot / "results.json")
    if not result or result["plan"] != original_plan:
        raise ValueError("Completed pilot and staged source inputs differ")
    if (original_plan["fixed_solver_weight_digest"] != SOLVER_DIGEST
            or original_plan["grading_puzzles"] != PILOT_PUZZLES or original_plan["attempts_per_puzzle"] != 1):
        raise ValueError("Unexpected pilot solver or evaluation schedule")
    harnesses = {}
    for label, (name, correct, digest) in LOCKED.items():
        if label == "incumbent":
            path = Path(original_plan["incumbent"])
            if (path.parent.name != name or original_plan["incumbent_sha256"] != digest
                    or result["incumbent_solved_puzzles"] != correct):
                raise ValueError("Pilot incumbent differs from the prespecified reference")
        else:
            row, = (r for r in result["conditions"][label]["slots"] if r["session"] == 2 and r["harness"] == name)
            if (row["status"], row["harness_sha256"], row["solved_puzzles"], row["evaluated_puzzles"]) != (
                    "evaluated", digest, correct, PILOT_PUZZLES):
                raise ValueError(f"Pilot result differs for the prespecified {label} edit")
            path = pilot / label / "format_check/session2/harnesses" / name / "harness.py"
        if sha(path) != digest:
            raise ValueError(f"Locked {label} harness changed: {path}")
        harnesses[label] = {"name": name, "path": str(path), "sha256": digest, "pilot_solved_puzzles": correct}
    return harnesses


def matched_settings(config, data, count):
    """Check the actual runtime config and remove just the fields expected to vary between runs."""
    value = deepcopy(config)
    if set(value["task_profiles"]) != {"mh_val"} or value["seeds"] != [SEED] or len(value["models"]) != 1:
        raise ValueError("Expected one scoring profile, one model and seed 42")
    profile = value["task_profiles"]["mh_val"]
    if (Path(profile.pop("dataset_path")).resolve() != data.resolve()
            or profile.pop("limit") != count or value["eval"].pop("limit") != count):
        raise ValueError(f"Scoring configuration does not select the intended {count}-puzzle dataset")
    value["models"][0].pop("api_base")
    return value


def paired_outcomes(directory, name, outcome, data, ids):
    if outcome["status"] != "evaluated":
        raise RuntimeError(f"{name} confirmation failed: {outcome.get('reason', outcome['status'])}. See {directory}")
    val_file, = (directory / "logs/mh_val" / name).glob("*/val.json")
    metadata = read_json(val_file)["metadata"]
    if (Path(metadata["dataset_path"]).resolve() != data.resolve()
            or metadata["seed"] != SEED or metadata["limit"] != len(ids)):
        raise ValueError(f"Grader metadata does not match the locked holdout: {val_file}")
    # The pinned runner redacts public IDs, but stores future results by the original
    # index and writes trajectories in _read_examples order, even with parallel rollouts.
    by_id = {}
    with (val_file.parent / "trajectories.jsonl").open() as traces:
        for puzzle_id, line in zip(ids, traces, strict=True):
            trace = json.loads(line)
            if trace["example_id"] not in ("redacted", puzzle_id) or type(trace["correct"]) is not bool:
                raise ValueError(f"Unexpected trajectory identity or outcome for puzzle {puzzle_id}")
            by_id[puzzle_id] = trace["correct"]
    solved = sum(by_id.values())
    if (len(by_id) != len(ids) or outcome["evaluated_puzzles"] != len(ids)
            or outcome["solved_puzzles"] != solved or not math.isclose(outcome["solve_rate"], solved / len(ids))):
        raise ValueError(f"Puzzle outcomes and grader totals disagree: {val_file}")
    return dict(outcome, correct_by_puzzle=by_id)


def run(state, pilot, out):
    if any(out.is_relative_to(src) or src.is_relative_to(out) for src in (state, pilot)):
        raise ValueError("Use a separate confirmation output directory")
    home, domain = Path(os.environ["LADDER_HOME"]), Path(os.environ["DOMAIN_DIR"])
    original = comparison_inputs(state, domain)
    harnesses = locked_harnesses(pilot, original)
    out.mkdir(parents=True, exist_ok=True)
    data = prepare_holdout(domain, out)
    manifest = read_json(out / "holdout-manifest.json")
    checkpoint = original["fixed_solver_and_trained_proposer"]
    write_grading_config(home, domain, out, checkpoint, data, PUZZLES)
    settings = matched_settings(read_json(out / "grader/config.json"), data, PUZZLES)
    pilot_settings = matched_settings(read_json(pilot / "grader/config.json"), pilot / "grader/grade.parquet", PILOT_PUZZLES)
    if settings != pilot_settings:
        raise ValueError("Solver settings differ from the completed pilot")
    plan = {"harnesses": harnesses, "fixed_solver_weight_digest": SOLVER_DIGEST, "checkpoint": checkpoint,
            "pilot_grading_puzzles": PILOT_PUZZLES, "pilot_result_sha256": sha(pilot / "results.json"),
            "grading_puzzles": PUZZLES, "seed": SEED, "attempts_per_puzzle": 1, "holdout_sha256": sha(data),
            "scoring_settings": settings}
    if plan["holdout_sha256"] != manifest["parquet_sha256"]:
        raise ValueError("Holdout content differs from its manifest")
    marker = out / "plan.json"
    if marker.exists() and read_json(marker) != plan:
        raise ValueError("Saved confirmation plan differs from current inputs")
    if not marker.exists():
        write_json(marker, plan)
    if phase_passed(out):
        if (read_json(out / "results.json") or {}).get("plan") != plan:
            raise ValueError("Saved confirmation result is missing or belongs to a different plan")
        status(out, "confirmation already complete", "holdout confirmation")
        return

    os.chdir(domain)
    from autoharness_chess_puzzle.runner import _read_examples
    from meta_harness.meta_harness_chess_puzzle import run_sweep

    ids = [e.example_id for e in _read_examples(data, seed=SEED, limit=PUZZLES)]
    if len(ids) != PUZZLES or len(set(ids)) != PUZZLES or set(ids) != {r["puzzle_id"] for r in manifest["puzzles"]}:
        raise ValueError("Evaluator and holdout manifest disagree on puzzle identities")
    require_time("starting the confirmation grader")
    status(out, "starting the frozen 4B confirmation grader", "holdout confirmation")
    engine = PersistentSearch()
    conditions = {}
    try:
        engine.initialize()
        if engine.digest != SOLVER_DIGEST:
            raise ValueError("Confirmation solver weights differ from the pilot")
        for label, spec in harnesses.items():
            directory = out / "scores" / label
            prior = read_json(directory / "outcome.json")
            if prior and prior["status"] != "evaluated":
                set_aside(directory)
            status(out, f"confirming {label} ({spec['name']}, {PUZZLES} puzzles)", "holdout confirmation")
            outcome = evaluate(engine, run_sweep, directory, spec["name"], Path(spec["path"]))
            if outcome["harness_sha256"] != spec["sha256"]:
                raise ValueError(f"Scored {label} harness differs from locked candidate")
            try:
                conditions[label] = paired_outcomes(directory, spec["name"], outcome, data, ids)
            except (OSError, KeyError, TypeError, ValueError):
                # Preserve the incomplete paired evidence and rerun this score on resume.
                set_aside(directory)
                raise
    finally:
        engine.close()
    write_json(out / "results.json", {"plan": plan, "conditions": conditions})
    write_json(out / "passed.json", {"passed": True})
    status(out, "confirmation complete", "holdout confirmation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("state", "pilot", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    run(args.state.resolve(), args.pilot.resolve(), args.out.resolve())
