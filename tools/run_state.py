"""Publish small run records without exposing partially written files."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path, value):
    path = Path(path)
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def phase_passed(directory):
    receipt = read_json(Path(directory) / "passed.json")
    return isinstance(receipt, dict) and receipt.get("passed") is True
