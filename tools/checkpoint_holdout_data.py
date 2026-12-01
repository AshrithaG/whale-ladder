"""Prepare the disjoint Lichess puzzle set for the checkpoint confirmation."""

import argparse
from contextlib import closing
import hashlib
import importlib.util
import json
from pathlib import Path

from data_fingerprint import FILES, sha256
from run_state import write_json

SOURCE = "Lichess/chess-puzzles@461725966ea46898ec6481372a6326de3281bfbd"
ORIGINAL_FINGERPRINT = "91c2fe70efad772c"
CONVERTER_SHA256 = "5e70aaa527bec3c1188ee88b582581a0584a55fd399c7ac4794e20a147e47b9a"
SALT = "krill-checkpoint-confirmation-v1"
POOL_SIZE = 2048
SAMPLE_SIZE = 256


def identities(rows):
    pairs = []
    for extra in rows:
        if isinstance(extra, str):
            extra = json.loads(extra)
        puzzle_id, position = extra["puzzle_id"], extra["position_key"]
        if not puzzle_id or not position or position != " ".join(extra["start_fen"].split()[:2]):
            raise ValueError("Missing puzzle ID or inconsistent post-trigger board position")
        pairs.append((puzzle_id, position))
    return pairs


def parquet_identities(path):
    import pyarrow.parquet as pq

    return identities(pq.read_table(path, columns=["extra_info"]).column("extra_info").to_pylist())


def select_rows(raw_rows, convert, previous_ids, previous_positions, pool_size, sample_size):
    used_ids, used_positions = set(previous_ids), set(previous_positions)
    pool = []
    for scanned, raw in enumerate(raw_rows, 1):
        if scanned % 5000 == 0:
            print(f"[holdout] scanned {scanned} source rows; eligible pool {len(pool)}/{pool_size}", flush=True)
        if (raw.get("PuzzleId") or raw.get("id")) in used_ids:
            continue
        row = convert(raw)
        if row is None or not 1 <= len(row["extra_info"]["solution_moves"]) <= 9:
            continue
        (puzzle_id, position), = identities([row["extra_info"]])
        if puzzle_id in used_ids or position in used_positions:
            continue
        used_ids.add(puzzle_id)
        used_positions.add(position)
        digest = hashlib.sha256(f"{SALT}\n{position}".encode()).hexdigest()
        row["extra_info"]["split"] = "checkpoint_holdout"
        pool.append((digest, puzzle_id, row))
        if len(pool) == pool_size:
            pool.sort(key=lambda entry: (entry[0], entry[1]))
            return [entry[2] for entry in pool[:sample_size]], scanned
    raise ValueError(f"Only {len(pool)} eligible distinct puzzles found; expected {pool_size}")


def validate_sample(path, previous_ids, previous_positions):
    pairs = parquet_identities(path)
    ids = {item[0] for item in pairs}
    positions = {item[1] for item in pairs}
    if not len(pairs) == len(ids) == len(positions) == SAMPLE_SIZE:
        raise ValueError("Fresh sample size or uniqueness check failed")
    if ids & previous_ids or positions & previous_positions:
        raise ValueError("Fresh sample overlaps original train, search-validation or test puzzles")
    return [{"puzzle_id": puzzle_id, "position_key": position} for puzzle_id, position in pairs]


def prepare_holdout(domain: Path, out: Path) -> Path:
    """Publish the manifest last. The caller holds the run lock for this directory."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    original = domain / "data/chess_puzzle"
    hashes = {name: sha256(original / name) for name in FILES}
    lines = [f"{hashes[name]}  {name}" for name in FILES]
    fingerprint = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]
    if fingerprint != ORIGINAL_FINGERPRINT:
        raise ValueError(f"Original chess split fingerprint {fingerprint} differs from {ORIGINAL_FINGERPRINT}")
    previous_ids, previous_positions = set(), set()
    split_sizes = {}
    for name in FILES:
        pairs = parquet_identities(original / name)
        split_sizes[name] = len(pairs)
        previous_ids.update(puzzle_id for puzzle_id, _ in pairs)
        previous_positions.update(position for _, position in pairs)

    converter = domain / "scripts/prepare_chess_puzzle_data.py"
    if sha256(converter) != CONVERTER_SHA256:
        raise ValueError("Local chess converter differs from WHALE commit 63faf4d")
    protocol = {
        "source": SOURCE, "converter_sha256": CONVERTER_SHA256,
        "original_split_sha256": hashes, "original_split_rows": split_sizes,
        "original_data_fingerprint": fingerprint, "pool_size": POOL_SIZE, "puzzle_count": SAMPLE_SIZE,
        "selection": "First eligible distinct positions in pinned source order. Rank the pool by "
                     "SHA-256(salt + newline + post-trigger position_key), breaking ties by puzzle ID.",
        "salt": SALT, "min_solution_plies": 1, "max_solution_plies": 9,
    }
    out.mkdir(parents=True, exist_ok=True)
    parquet = out / "holdout.parquet"
    manifest = out / "holdout-manifest.json"
    if manifest.exists():
        receipt = json.loads(manifest.read_text())
        if (any(receipt.get(key) != value for key, value in protocol.items()) or
                receipt.get("parquet_sha256") != sha256(parquet) or
                receipt.get("puzzles") != validate_sample(parquet, previous_ids, previous_positions)):
            raise ValueError("Saved holdout does not match the recorded sample or the confirmation protocol")
        return parquet

    spec = importlib.util.spec_from_file_location("krill_holdout_prep", converter)
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    print(f"[holdout] selecting {SAMPLE_SIZE} fresh puzzles from {SOURCE}", flush=True)
    with closing(prep._iter_hf_parquet_rows(SOURCE)) as stream:
        rows, scanned = select_rows(stream, prep.convert_lichess_row, previous_ids, previous_positions,
                                    POOL_SIZE, SAMPLE_SIZE)
    pending = out / ".holdout.pending.parquet"
    try:
        pq.write_table(pa.Table.from_pylist(rows), pending)
        puzzles = validate_sample(pending, previous_ids, previous_positions)
        checksum = sha256(pending)
        if parquet.exists() and sha256(parquet) != checksum:
            raise ValueError("Uncommitted holdout differs from the deterministic rebuild")
        pending.replace(parquet)
        write_json(manifest, dict(protocol, source_rows_scanned=scanned, parquet_sha256=checksum,
                                  original_id_overlap=0, original_position_overlap=0, puzzles=puzzles))
    finally:
        pending.unlink(missing_ok=True)
    return parquet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(f"[holdout] ready: {prepare_holdout(args.domain, args.out)}", flush=True)
