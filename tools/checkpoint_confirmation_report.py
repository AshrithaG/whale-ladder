"""Export the completed chess holdout confirmation as a portable results folder."""

import argparse
import csv
import errno
import filecmp
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from data_fingerprint import sha256
from run_state import phase_passed


CONDITIONS = {"incumbent": "h6", "base": "h7", "trained": "h9"}


def validate_results(result, manifest):
    plan = result["plan"]
    puzzles = manifest["puzzles"]
    ids = [puzzle["puzzle_id"] for puzzle in puzzles]
    total = len(ids)
    if (total != 256 or len(set(ids)) != total
            or len({puzzle["position_key"] for puzzle in puzzles}) != total
            or plan["grading_puzzles"] != total or plan["attempts_per_puzzle"] != 1):
        raise ValueError("The confirmation requires 256 distinct puzzles and positions, with one attempt each")
    if plan["holdout_sha256"] != manifest["parquet_sha256"]:
        raise ValueError("The holdout manifest does not match the grading plan")
    if set(result["conditions"]) != set(CONDITIONS):
        raise ValueError("Expected completed scores for the incumbent, base and trained harnesses")
    for label, name in CONDITIONS.items():
        row = result["conditions"][label]
        scores = row["correct_by_puzzle"]
        spec = plan["harnesses"][label]
        if (spec["name"] != name or row["harness_sha256"] != spec["sha256"]
                or row["status"] != "evaluated" or row["evaluated_puzzles"] != total
                or scores.keys() != set(ids) or any(type(value) is not bool for value in scores.values())
                or sum(scores.values()) != row["solved_puzzles"]
                or row["solve_rate"] != sum(scores.values()) / total):
            raise ValueError(f"Incomplete or inconsistent per-puzzle scores for {label}")
    return ids


def write_tables(bundle, result, ids):
    conditions = result["conditions"]
    reference = conditions["incumbent"]["correct_by_puzzle"]
    total = len(ids)
    summary = []
    with (bundle / "holdout-summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "harness", "solved", "puzzles", "solve_percent",
                         "net_puzzles_vs_incumbent", "gain_pp_vs_incumbent", "gained_vs_incumbent",
                         "lost_vs_incumbent", "both_solved", "neither_solved"])
        for label in CONDITIONS:
            current = conditions[label]["correct_by_puzzle"]
            solved = sum(current.values())
            gained = sum(current[i] and not reference[i] for i in ids)
            lost = sum(reference[i] and not current[i] for i in ids)
            net = gained - lost
            name = result["plan"]["harnesses"][label]["name"]
            writer.writerow([label, name, solved, total, 100 * solved / total,
                             net, 100 * net / total, gained, lost, solved - gained, total - solved - lost])
            summary.append(f"| {label} | {name} | {solved}/{total} ({solved / total:.2%}) | {net:+d} |")
    with (bundle / "holdout-per-puzzle.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["puzzle_id", *(f"{label}_correct" for label in CONDITIONS)])
        for puzzle_id in ids:
            scores = [int(conditions[label]["correct_by_puzzle"][puzzle_id]) for label in CONDITIONS]
            writer.writerow([puzzle_id, *scores])
    return "\n".join(summary)


def copy_verified(source, target, expected_sha):
    shutil.copyfile(source, target)
    if sha256(target) != expected_sha:
        raise ValueError(f"Checksum mismatch for {source}")


def export(confirmation, destination):
    if not phase_passed(confirmation):
        raise ValueError(f"Confirmation has not finished: {confirmation}")
    result = json.loads((confirmation / "results.json").read_text())
    manifest = json.loads((confirmation / "holdout-manifest.json").read_text())
    ids = validate_results(result, manifest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".holdout-export-") as temporary:
        bundle = Path(temporary) / "bundle"
        (bundle / "harnesses").mkdir(parents=True)
        table = write_tables(bundle, result, ids)
        (bundle / "README.md").write_text(
            "# Chess harness confirmation on fresh puzzles\n\n"
            "We froze three programs from the 240-puzzle pilot before scoring them on 256 new Lichess puzzles. "
            "The incumbent was the cycle-1 starting harness. The base and trained entries were the highest-scoring "
            "pilot edits from the original Qwen3.5-4B and the cycle-10 WHALE_self checkpoint, respectively. "
            "The frozen cycle-10 WHALE_self solver made one attempt per puzzle with each harness.\n\n"
            "| Condition | Harness | Puzzles solved | Net puzzles vs. incumbent |\n"
            "| --- | --- | ---: | ---: |\n"
            + table + "\n\n"
            "The primary comparison is the trained edit against the incumbent. In the selection pilot these "
            "harnesses solved 31 and 20 of 240 puzzles, respectively. The fresh scores measure how well these "
            "specific edits transfer to new puzzles with the same solver. Each proposer contributed one "
            "preselected edit from one feedback context.\n\n"
            "## Files\n\n"
            "- `holdout-summary.csv` lists each solve rate and its paired comparison to the incumbent. "
            "Gained counts puzzles solved only with the edit. Lost counts puzzles solved only with the incumbent. "
            "Gain in percentage points equals 100 times (gained minus lost) divided by 256.\n"
            "- `holdout-per-puzzle.csv` contains one row per puzzle in manifest order. "
            "A 1 means solved and a 0 means unsolved.\n"
            "- `holdout-results.json` records the run settings, fixed model identity and individual outcomes.\n"
            "- `holdout-manifest.json` records the sample selection, puzzle IDs, board positions and dataset checksum.\n"
            "- `holdout.parquet` contains the exact 256-puzzle evaluation input.\n"
            "- `harnesses` contains the three evaluated Python programs, identified by condition and pilot name.\n",
            encoding="utf-8",
        )
        shutil.copyfile(confirmation / "results.json", bundle / "holdout-results.json")
        shutil.copyfile(confirmation / "holdout-manifest.json", bundle / "holdout-manifest.json")
        copy_verified(confirmation / "holdout.parquet", bundle / "holdout.parquet", manifest["parquet_sha256"])
        for label in CONDITIONS:
            info = result["plan"]["harnesses"][label]
            target = bundle / "harnesses" / f"{label}-{info['name']}.py"
            copy_verified(info["path"], target, info["sha256"])
        try:
            bundle.rename(destination)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            # An identical completed export is safe to reuse, including after a concurrent retry.
            for new in bundle.rglob("*"):
                if new.is_file():
                    old = destination / new.relative_to(bundle)
                    if not old.is_file() or not filecmp.cmp(new, old, shallow=False):
                        raise ValueError(f"A different or incomplete export already exists at {destination}") from exc
    print(f"Confirmation results: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.confirmation, args.destination)
