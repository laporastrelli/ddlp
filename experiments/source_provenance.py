#!/usr/bin/env python3
"""Capture or verify the exact Git source state used by an experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def _git(repo_dir: Path, *args: str, text: bool = False):
    return subprocess.run(
        ["git", *args],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=text,
    ).stdout


def source_state(repo_dir: Path) -> dict[str, str]:
    repo_dir = Path(repo_dir).resolve()
    revision = _git(repo_dir, "rev-parse", "HEAD", text=True).strip()
    digest = hashlib.sha256()
    digest.update(b"tracked-diff\0")
    digest.update(_git(repo_dir, "diff", "--binary", "HEAD"))

    untracked_raw = _git(
        repo_dir,
        "ls-files",
        "--others",
        "--exclude-standard",
        "-z",
    )
    untracked = sorted(
        path for path in untracked_raw.decode().split("\0") if path
    )
    for relative in untracked:
        path = repo_dir / relative
        digest.update(b"\0untracked\0")
        digest.update(relative.encode())
        digest.update(b"\0")
        if path.is_file():
            digest.update(path.read_bytes())
        elif path.is_symlink():
            digest.update(path.readlink().as_posix().encode())
        else:
            digest.update(b"<non-file>")

    return {
        "source_revision": revision,
        "source_diff_sha256": digest.hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--expect-revision")
    parser.add_argument("--expect-diff-sha256")
    parser.add_argument("--format", choices=["json", "lines"], default="json")
    args = parser.parse_args()

    state = source_state(args.repo_dir)
    if (
        args.expect_revision is not None
        and state["source_revision"] != args.expect_revision
    ):
        raise SystemExit(
            "source revision changed after submission: "
            f"{state['source_revision']} != {args.expect_revision}"
        )
    if (
        args.expect_diff_sha256 is not None
        and state["source_diff_sha256"] != args.expect_diff_sha256
    ):
        raise SystemExit(
            "source diff changed after submission: "
            f"{state['source_diff_sha256']} != {args.expect_diff_sha256}"
        )
    if args.format == "lines":
        print(state["source_revision"])
        print(state["source_diff_sha256"])
    else:
        print(json.dumps(state, sort_keys=True))


if __name__ == "__main__":
    main()
