"""Stage the completed Modal chess run's comparison inputs on the Stampede3 login node."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

from run_state import write_json

VOLUME = "whale-ladder-gpu-yubo-whale-self-s42"
RUN = "whale_self-stampede3-self-matched-s42"
REMOTE = PurePosixPath("cycles", RUN)
FIRST = Path("whale_self-c1-search")
LAST = Path("whale_self-c10-search")
MODEL = Path("c10-train", "checkpoints", RUN, "global_step_10", "hf")
ROOT_FILES = {"cycle-plan.json", "passed.json", "results.json", "timing-report.json", "final-harness.py"}
MANIFEST = ".modal-comparison-inputs.json"


def read(path):
    return json.loads(path.read_text())


def check_plan(plan):
    expected = {"arm": "whale_self", "seed": 42, "cycles": 10, "steps_per_cycle": 1, "proposals": 3,
                "data_fingerprint": "91c2fe70efad772c", "solver": "Qwen/Qwen3.5-4B",
                "solver_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"}
    if any(plan.get(k) != value for k, value in expected.items()):
        raise ValueError("Unexpected chess solver, puzzle fingerprint or cycle configuration")


def plan_download(volume):
    check_plan(json.loads(b"".join(volume.read_file(f"/{REMOTE}/cycle-plan.json"))))
    passed = json.loads(b"".join(volume.read_file(f"/{REMOTE}/passed.json")))
    if passed.get("passed") is not True or passed.get("cycles") != 10:
        raise ValueError("The Modal run has not completed all ten cycles")
    invocation = passed.get("invocation", "")
    if not re.fullmatch("[0-9a-f]+", invocation):
        raise ValueError("Missing final controller invocation")
    pointer = b"".join(volume.read_file(f"/{REMOTE}/{FIRST}/harness-run-dir")).decode().strip()
    context = PurePosixPath(pointer)
    if context.parent.name != "harness-runs" or not re.fullmatch(
        rf"mh-persistent-j[\w-]+-{re.escape(RUN)}-c1-[0-9a-f]+", context.name
    ):
        raise ValueError(f"Unexpected cycle 1 feedback directory: {pointer}")
    feedback = PurePosixPath("harness-runs", context.name)
    files = {}
    directories = []
    # The completed volume is immutable for this transfer. Listing metadata once avoids
    # fetching any training checkpoints, rollouts, or other cycles' feedback.
    for entry in volume.iterdir("/", recursive=True):
        remote = PurePosixPath(entry.path.lstrip("/"))
        if ".." in remote.parts:
            raise ValueError(f"Invalid remote entry: {entry.path}")
        if remote.is_relative_to(feedback):
            local = FIRST / "context" / remote.relative_to(feedback)
        elif remote.is_relative_to(REMOTE):
            local = Path(remote.relative_to(REMOTE))
            keep = (str(local) in ROOT_FILES or re.fullmatch(r"provenance-[0-9a-f]+\.json", str(local))
                    or local in (FIRST / "passed.json", LAST / "passed.json") or local.is_relative_to(MODEL))
            if not keep:
                continue
        else:
            continue
        if entry.type.name == "DIRECTORY":
            directories.append(str(local))
        elif entry.type.name == "FILE":
            files[str(local)] = {"source": str(remote), "bytes": entry.size, "mtime": entry.mtime}
        else:
            raise ValueError(f"Unsupported entry type in comparison inputs: {remote}")
    required = ROOT_FILES | {str(FIRST / "passed.json"), str(LAST / "passed.json"),
                             f"provenance-{invocation}.json", str(FIRST / "context/logs/accepted_harness.txt")}
    model_files = (".merge_complete", "config.json", "tokenizer_config.json", "tokenizer.json")
    required.update(str(MODEL / name) for name in model_files)
    if missing := required - files.keys():
        raise ValueError(f"Missing inputs on the Modal volume: {sorted(missing)}")
    if not any(Path(p).parent == MODEL and p.endswith(".safetensors") and e["bytes"] for p, e in files.items()):
        raise ValueError("Missing final model weights on the Modal volume")
    return {"volume": VOLUME, "volume_id": volume.object_id, "files": files, "directories": sorted(directories)}


def check_model(model):
    for name in (".merge_complete", "config.json", "tokenizer_config.json", "tokenizer.json"):
        if not (model / name).is_file():
            raise ValueError(f"Missing {model / name}")
    shards = {p.name for p in model.glob("*.safetensors")}
    index = model / "model.safetensors.index.json"
    expected = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not shards or shards != expected:
        raise ValueError(f"Incomplete model shards in {model}")
    for name in shards:
        path = model / name
        with path.open("rb") as stream:
            # safetensors begins with the byte length of its JSON header; offsets
            # in the header address the exact tensor payload following that header.
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= 100_000_000:
                raise ValueError(f"Invalid safetensors header in {path}")
            header = json.loads(stream.read(length))
            end = max(entry["data_offsets"][1] for key, entry in header.items() if key != "__metadata__")
            if end <= 0 or path.stat().st_size != 8 + length + end:
                raise ValueError(f"Incomplete tensor data in {path}")


def check_inputs(state, destination=None):
    """Validate on disk, including the published pointer that the experiment actually uses."""
    destination = destination or state
    check_plan(read(state / "cycle-plan.json"))
    receipts = [read(state / phase / "passed.json") for phase in (Path("."), FIRST, LAST)]
    if any(receipt.get("passed") is not True for receipt in receipts):
        raise ValueError("The run and the first and final searches must all have passed")
    final_digest = receipts[-1].get("solver_weight_digest", "")
    if not re.fullmatch("[0-9a-f]{64}", final_digest) or final_digest != receipts[-1].get("proposer_weight_digest"):
        raise ValueError("Missing or inconsistent final weight identity")
    invocation = receipts[0].get("invocation", "")
    if not re.fullmatch("[0-9a-f]+", invocation):
        raise ValueError("Invalid completed run provenance")
    provenance = read(state / f"provenance-{invocation}.json")
    if provenance.get("execution_mode") != "real" or provenance.get("invocation") != invocation:
        raise ValueError("Unexpected final run provenance")
    report = read(state / "results.json")
    if report["problems"] or len(report["cycles"]) != 10 or report["final_test"]["rollouts"] != 2048:
        raise ValueError("Incomplete main experiment results")
    pointer = Path((state / FIRST / "harness-run-dir").read_text().strip())
    if not pointer.is_absolute():
        raise ValueError("Cycle 1 feedback pointer must be an absolute TACC path")
    manifest = state / MANIFEST
    if manifest.exists():
        if pointer != destination / FIRST / "context":
            raise ValueError(f"Feedback pointer refers to a different destination: {pointer}")
        for relative, entry in read(manifest)["files"].items():
            path = state / relative
            if not path.is_file() or path.stat().st_size != entry["bytes"]:
                raise ValueError(f"Incomplete staged input: {path}")
        context = state / FIRST / "context"
    else:
        context = pointer  # Also support a completed native run or manual migration.
    incumbent = (context / "logs/accepted_harness.txt").read_text().strip()
    if not re.fullmatch(r"h[0-9]+", incumbent) or incumbent != report["cycles"][0]["search"]["accepted"]:
        raise ValueError("Cycle 1 incumbent does not match the original results")
    logs = context / "logs"
    if not ((logs / "evolution_summary.jsonl").is_file() and (logs / "frontier_val.json").is_file()
            and any((logs / "mh_val" / incumbent).glob("*/val.json"))):
        raise ValueError(f"Missing cycle 1 feedback evidence in {logs}")
    harness = context / "harnesses" / incumbent / "harness.py"
    for path, checksum in ((harness, report["cycles"][0]["search"]["accepted_harness"]),
                           (state / "final-harness.py", report["final_test"]["harness"])):
        if hashlib.sha256(path.read_bytes()).hexdigest()[:12] != checksum:
            raise ValueError(f"Harness does not match the original results: {path}")
    check_model(state / MODEL)


def copy_file(volume, entry, target):
    size = entry["bytes"]
    if target.is_file() and target.stat().st_size == size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name("." + target.name + ".downloading")
    transferred, next_percent = 0, 10

    def progress(advance=0):
        nonlocal transferred, next_percent
        transferred += advance
        if size >= 100_000_000 and transferred * 100 >= size * next_percent:
            print(f"  {target.name}: {transferred / size:.0%}", flush=True)
            next_percent = 10 * (int(10 * transferred / size) + 1)

    with partial.open("wb") as stream:
        if size:
            volume.read_file_into_fileobj("/" + entry["source"], stream, progress_cb=progress)
    if partial.stat().st_size != size:
        raise ValueError(f"Incomplete download: {target.name}")
    partial.replace(target)


def stage(volume, state):
    manifest = plan_download(volume)
    files = manifest["files"]
    print(f"Selected {len(files)} files, {sum(v['bytes'] for v in files.values()) / 1e9:.2f} GB", flush=True)
    if state.exists():
        raise ValueError(f"Existing run directory will not be replaced: {state}")
    work = state.with_name("." + state.name + ".modal-stage")
    work.mkdir(exist_ok=True)
    marker = work / MANIFEST
    if marker.exists():
        if read(marker) != manifest:
            raise ValueError(f"Previous partial download had different inputs; inspect {work}")
    elif any(work.iterdir()):
        raise ValueError(f"Unrecognized staging directory: {work}")
    else:
        write_json(marker, manifest)
    for relative in manifest["directories"]:
        (work / relative).mkdir(parents=True, exist_ok=True)
    for i, (relative, entry) in enumerate(sorted(files.items()), 1):
        copy_file(volume, entry, work / relative)
        if i % 25 == 0:
            print(f"  {i}/{len(files)} files ready", flush=True)
    (work / FIRST / "harness-run-dir").write_text(str(state / FIRST / "context") + "\n")
    check_inputs(work, destination=state)
    work.rename(state)  # Same filesystem. The launcher never sees a partial import.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check the staged inputs offline")
    mode.add_argument("--plan", action="store_true", help="list the remote transfer size without staging files")
    args = parser.parse_args()
    if args.plan:
        import modal
        manifest = plan_download(modal.Volume.from_name(VOLUME, environment_name="main"))
        entries = manifest["files"]
        size = sum(v["bytes"] for v in entries.values())
        print(f"{VOLUME} ({manifest['volume_id']}): {len(entries)} files, {size / 1e9:.2f} GB")
        return
    root = os.environ.get("LADDER_ROOT")
    if not root and not os.environ.get("SCRATCH"):
        parser.error("Set SCRATCH on Stampede3 or set LADDER_ROOT explicitly")
    root = (Path(root) if root else Path(os.environ["SCRATCH"]) / "krill/whale-self-s42").resolve()
    state = root / "runs/cycles" / RUN
    if args.check or state.exists():
        check_inputs(state)
    else:
        control = root / "stampede3"
        control.mkdir(parents=True, exist_ok=True)
        with (control / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state.parent.mkdir(parents=True, exist_ok=True)
            import modal
            stage(modal.Volume.from_name(VOLUME, environment_name="main"), state)
    print(f"Comparison inputs ready: {state}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Comparison inputs not ready: {exc}")
