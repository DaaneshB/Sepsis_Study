"""Run the data-leak guard on EVERY file version added or changed in a commit range.

CI uses this on pull requests. Checking only the final tree is not enough: a file added
in one commit and deleted in the next is gone from the tree but still in the branch
history, so it would still reach GitHub. The script:

  * walks every commit in BASE..HEAD;
  * takes each file added, modified or type-changed in it (everything but deletions),
    with renames split into delete + add, so a renamed file is seen under its new name;
  * blocks submodules (gitlinks), which could point at an external data repo;
  * writes that exact file version (from git, not the working tree) to a scratch folder;
  * runs scripts/check_repo_safety.py checks on it: names, sizes, notebook outputs, secrets
    and MIMIC-style ids.

Paths come from git with -z, so spaces and non-ASCII names are handled exactly.

Usage:
    python scripts/check_history.py origin/main HEAD   # a PR / branch
    python scripts/check_history.py --all HEAD         # everything reachable from HEAD
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("check_repo_safety", _HERE / "check_repo_safety.py")
guard = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(guard)


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout


class RangeError(RuntimeError):
    pass


def commits_in_range(repo: Path, base: str | None, head: str) -> list[str]:
    """Commits in base..head, oldest first; base=None means all ancestors of head."""
    rng = head if base is None else f"{base}..{head}"
    try:
        out = _git(repo, "rev-list", "--reverse", rng).decode()
    except subprocess.CalledProcessError as exc:
        raise RangeError(
            f"cannot list commits in {rng}: {exc.stderr.decode(errors='replace').strip()}. "
            "Does the base ref exist? In CI, checkout needs fetch-depth: 0."
        ) from exc
    return out.split()


def changed_entries(repo: Path, sha: str) -> list[tuple[str, str]]:
    """(path, new_mode) for every path this commit adds, modifies or changes type of.

    Everything except deletions (--diff-filter=d), so symlink->file type changes are seen.
    Merges are compared to their first parent.
    """
    out = _git(
        repo,
        "-c",
        "core.quotePath=false",
        "diff-tree",
        "-r",
        "-z",
        "--no-renames",
        "--no-commit-id",
        "--root",
        "-m",
        "--first-parent",
        "--diff-filter=d",
        sha,
    )
    parts = out.split(b"\0")
    entries = {}
    i = 0
    while i < len(parts) - 1:
        meta = parts[i].decode("ascii", errors="replace")
        if not meta.startswith(":"):
            i += 1
            continue
        path = parts[i + 1].decode("utf-8", errors="surrogateescape")
        new_mode = meta[1:].split()[1]
        entries[path] = new_mode
        i += 2
    return sorted(entries.items())


def check_range(repo: Path, base: str | None, head: str):
    """Return (failures, warnings, n_checked) as lists of (sha:path, message)."""
    failures, warnings, n = [], [], 0
    for sha in commits_in_range(repo, base, head):
        entries = changed_entries(repo, sha)
        if not entries:
            continue
        paths = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for p, mode in entries:
                if mode == "160000":  # gitlink / submodule
                    failures.append(
                        (
                            f"{sha[:8]}:{p}",
                            "submodule (could point at an external data repo); not allowed",
                        )
                    )
                    continue
                dest = root / Path(*p.split("/"))
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(_git(repo, "show", f"{sha}:{p}"))
                paths.append(p)
            f, w = guard.check_files(paths, root) if paths else ([], [])
        n += len(entries)
        failures += [(f"{sha[:8]}:{p}", m) for p, m in f]
        warnings += [(f"{sha[:8]}:{p}", m) for p, m in w]
    return failures, warnings, n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", nargs="?", help="base ref (omit with --all)")
    parser.add_argument("head", nargs="?", default="HEAD")
    parser.add_argument(
        "--all", action="store_true", help="scan every ancestor of HEAD (first push / force-push)"
    )
    parser.add_argument("--repo", default=".")
    args = parser.parse_args(argv)
    if args.all:
        # with --all, a single positional is the head
        head = args.base or "HEAD"
        base = None
    elif args.base is None:
        parser.error("give a base ref, or use --all")
    else:
        base, head = args.base, args.head

    try:
        failures, warnings, n = check_range(Path(args.repo).resolve(), base, head)
    except RangeError as exc:
        print(f"History safety check FAILED: {exc}")
        return 1
    for where, msg in warnings:
        print(f"WARNING  {where}: {msg}")
    for where, msg in failures:
        print(f"BLOCKED  {where}: {msg}")
    if failures:
        print(
            f"\nHistory safety check FAILED: {len(failures)} problem(s). Even deleted files stay "
            "in branch history. Rewrite the branch (see README) before it is merged."
        )
        return 1
    where = f"all history of {head}" if base is None else f"{base}..{head}"
    print(f"History safety check passed ({n} file version(s) in {where}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
