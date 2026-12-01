"""Check that the proposer's Write reaches the file the experiment can read."""
import json
from pathlib import Path
import sys
import time


def check_write(work, run_session):
    # Keep the public mount path. A provider's physical cwd can differ from it.
    work = work.absolute()
    target = work / "check.txt"
    arguments = json.dumps({"file_path": str(target), "content": "ladder"})
    started = time.monotonic()
    result = run_session(
        prompt=f"Use the Write tool with these exact arguments: {arguments}\n"
               "Copy the file_path verbatim. Then reply with the single word DONE.",
        model="ladder-proposer",
        allowed_tools=["Read", "Write", "Edit", "Glob", "Grep"],
        cwd=str(work), log_dir=str(work / "claude_sessions"),
        name="proposer-check", timeout_seconds=900,
    )
    writes = [tc for tc in result.tool_calls if tc.name == "Write"]
    successful_paths = [tc.input["file_path"] for tc in writes
                        if not tc.is_error and isinstance(tc.input.get("file_path"), str)]
    # Claude Code may report either the mount alias or its physical path.
    used_target = any((work / path).resolve() == target.resolve() for path in successful_paths)
    correct = used_target and target.is_file() and target.read_bytes().strip() == b"ladder"
    return {
        "exit_code": result.exit_code, "wrote_file_correctly": correct,
        "expected_file": str(target), "write_paths": [tc.input.get("file_path") for tc in writes],
        "final_text": result.text.strip()[:200], "tool_calls": [tc.name for tc in result.tool_calls],
        "tool_errors": sum(1 for tc in result.tool_calls if tc.is_error),
        "token_usage": result.token_usage, "seconds": round(time.monotonic() - started, 1),
        "stderr_tail": result.stderr[-800:],
    }


if __name__ == "__main__":
    from meta_harness import claude_wrapper

    work = Path(sys.argv[1])
    summary = check_write(work, claude_wrapper.run)
    record = json.dumps(summary, indent=2)
    print(record)
    (work / "check_result.json").write_text(record + "\n")
    sys.exit(0 if summary["exit_code"] == 0 and summary["wrote_file_correctly"] else 1)
