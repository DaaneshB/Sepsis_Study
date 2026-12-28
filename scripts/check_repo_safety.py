"""Data-leak guard for the Sepsis_Study repo (PhysioNet DUA protection).

Runs on the files git tracks (or on paths given as arguments) and FAILS if any of them
looks like data, outputs or credentials rather than code:

  1. a Jupyter notebook that still has outputs, execution counts or pasted attachments;
  2. a file with a data / archive / Office / model-weight / credential extension or name
     (small, invented fixtures under tests/fixtures/ are the only exception);
  3. a file inside a data/, cache/, outputs/ (any depth) or results/ (repo root) folder;
  4. a file larger than --max-bytes (default 1 MB), or a fixture larger than 50 KB;
  5. secrets inside a file: a Google service-account key, a Hugging Face token or a GitHub token;
  6. MIMIC-style identifiers inside tests/fixtures/ (fixtures must be invented).

Elsewhere, 5-49 MIMIC-style identifiers in one file WARN and 50+ FAIL (a doc may mention a
few ids; only a data export has dozens).
Matching is case-insensitive, because .gitignore is case-insensitive on Windows/macOS.

This is DETECTION, not prevention: once something is pushed it is on GitHub. See README
"If MIMIC data is ever committed".

Standard library only, so it runs in pre-commit and CI without installing anything.

Usage:
    python scripts/check_repo_safety.py              # checks `git ls-files`
    python scripts/check_repo_safety.py a.py b.ipynb # checks the given paths
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

MAX_BYTES_DEFAULT = 1_000_000
FIXTURE_MAX_BYTES = 50_000

BLOCKED_EXTENSIONS = {
    # tabular / binary data
    ".csv",
    ".tsv",
    ".parquet",
    ".feather",
    ".arrow",
    ".avro",
    ".orc",
    ".pkl",
    ".pickle",
    ".jsonl",
    ".npy",
    ".npz",
    ".h5",
    ".hdf5",
    ".db",
    ".sqlite",
    ".duckdb",
    ".rds",
    ".rdata",
    ".sas7bdat",
    ".dta",
    ".sav",
    ".joblib",
    ".sqlite3",
    ".dat",
    ".mat",
    # archives / compressed
    ".zip",
    ".gz",
    ".tar",
    ".tgz",
    ".7z",
    ".rar",
    ".bz2",
    ".xz",
    ".zst",
    ".lz4",
    # Office
    ".pptx",
    ".ppt",
    ".docx",
    ".doc",
    ".xlsx",
    ".xlsm",
    ".xlsb",
    ".xls",
    ".ods",
    # model weights / checkpoints
    ".safetensors",
    ".bin",
    ".gguf",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    # keys
    ".pem",
    ".key",
}

BLOCKED_NAME_PATTERNS = [
    ".env",
    ".env.*",
    "service-account*.json",
    "application_default_credentials.json",
    "credentials.json",
    "client_secret*.json",
    "token.json",
    "*-[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f].json",  # GCP key download name
    "*hf_token*",
    "*.json.key",
    "~$*",
]
ALLOWED_NAMES = {".env.example"}

BLOCKED_DIRS_ANY_DEPTH = {
    "data",
    "cache",
    "outputs",
    "hf_cache",
    ".huggingface",
    ".ipynb_checkpoints",
}
BLOCKED_DIRS_ROOT = {"results", "results_local"}  # docs/results/ (totals only) stays allowed

# Small, INVENTED fixtures for unit tests may live here, in these formats only.
FIXTURE_DIR = PurePosixPath("tests/fixtures")
FIXTURE_ALLOWED_EXTENSIONS = {".csv", ".tsv", ".jsonl"}

# MIMIC-IV ids: subject_id 1xxxxxxx, hadm_id 2xxxxxxx, stay_id 3xxxxxxx; note_id "1xxxxxxx-DS-n".
MIMIC_ID = re.compile(r"(?<!\d)[123]\d{7}(?!\d)")
MIMIC_NOTE_ID = re.compile(r"(?<![\w])1\d{7}-(?:DS|RR)-\d+", re.IGNORECASE)
MIMIC_IDS_PER_FILE_WARN = 5
MIMIC_IDS_PER_FILE_FAIL = 50  # no code or doc file needs this many; a data export does

SECRET_PATTERNS = [
    (re.compile(r'"type"\s*:\s*"service_account"'), "Google service-account key"),
    (re.compile(r'"private_key"\s*:'), "private key"),
    (re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{30,}"), "Hugging Face token"),
    (
        re.compile(r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
        "GitHub token",
    ),
]

BINARY_SNIFF_BYTES = 4096

# Warnings for things that look like saved model outputs outside the blocked folders.
LARGE_TEXT_WARN_BYTES = 200_000
OUTPUT_NAME_HINTS = ("pred", "output", "response", "generation", "completion")
OUTPUT_NAME_SUFFIXES = {".json", ".txt"}


def _posix(path: str) -> PurePosixPath:
    return PurePosixPath(path.replace("\\", "/"))


def _in_fixtures(rel: PurePosixPath) -> bool:
    return FIXTURE_DIR in rel.parents


def tracked_files(repo_root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=repo_root, check=True, capture_output=True
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def _read_text(path: Path) -> str | None:
    """Text content, or None for binary files."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):  # UTF-16 text export (BOM)
        return raw.decode("utf-16", errors="ignore")
    if b"\0" in raw[:BINARY_SNIFF_BYTES]:
        return None
    return raw.decode("utf-8", errors="ignore")


def check_notebook(path: Path) -> list[str]:
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"notebook is not readable JSON ({exc.__class__.__name__})"]
    problems = []
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("attachments"):
            problems.append(f"cell {i} has pasted attachments (screenshots can contain rows)")
        if cell.get("cell_type") != "code":
            continue
        if cell.get("outputs"):
            problems.append(f"cell {i} has outputs (clear all outputs before committing)")
        if cell.get("execution_count") is not None:
            problems.append(f"cell {i} has an execution count (clear all outputs)")
    if nb.get("metadata", {}).get("widgets"):
        problems.append("notebook metadata holds widget state (clear outputs)")
    return problems


def check_name(rel: PurePosixPath) -> list[str]:
    problems = []
    name = rel.name.lower()
    suffix = rel.suffix.lower()
    dirs = [p.lower() for p in rel.parts[:-1]]

    if ".." in rel.parts:
        problems.append("path contains '..'")
    if any(d in BLOCKED_DIRS_ANY_DEPTH for d in dirs) or (dirs and dirs[0] in BLOCKED_DIRS_ROOT):
        problems.append("lives in a data/cache/outputs/results folder")

    if name not in ALLOWED_NAMES:
        for pattern in BLOCKED_NAME_PATTERNS:
            if fnmatch.fnmatchcase(name, pattern.lower()):
                problems.append(
                    f"file name matches blocked pattern '{pattern}' (credential/lock file)"
                )
                break

    if suffix in BLOCKED_EXTENSIONS:
        if not (_in_fixtures(rel) and suffix in FIXTURE_ALLOWED_EXTENSIONS):
            problems.append(f"blocked file type '{suffix}' (data, archive, Office, weights or key)")
    return problems


def check_content(rel: PurePosixPath, text: str) -> tuple[list[str], list[str]]:
    """(failures, warnings) from file content."""
    failures, warnings = [], []
    for pattern, what in SECRET_PATTERNS:
        if pattern.search(text):
            failures.append(f"contains what looks like a {what}")
    n_ids = len(MIMIC_ID.findall(text)) + len(MIMIC_NOTE_ID.findall(text))
    if _in_fixtures(rel) and (n_ids >= 1):
        failures.append(f"fixture contains {n_ids} MIMIC-style id(s); fixtures must be invented")
    elif n_ids >= MIMIC_IDS_PER_FILE_FAIL:
        failures.append(f"{n_ids} MIMIC-style ids in this file; this looks like exported data")
    elif n_ids >= MIMIC_IDS_PER_FILE_WARN:
        warnings.append(f"{n_ids} MIMIC-style ids in this file; make sure none are real")
    return failures, warnings


def check_files(paths: list[str], repo_root: Path, max_bytes: int = MAX_BYTES_DEFAULT):
    """Return (failures, warnings) as lists of (path, message)."""
    failures, warnings = [], []
    for raw in paths:
        rel = _posix(raw)
        full = repo_root / Path(*rel.parts)
        for msg in check_name(rel):
            failures.append((str(rel), msg))
        if not full.is_file():  # deleted files: name checks above still apply
            continue
        size = full.stat().st_size
        limit = FIXTURE_MAX_BYTES if _in_fixtures(rel) else max_bytes
        if size > limit:
            failures.append((str(rel), f"{size:,} bytes is over the {limit:,}-byte limit"))
        if rel.suffix.lower() == ".ipynb":
            for msg in check_notebook(full):
                failures.append((str(rel), msg))
        if not _in_fixtures(rel) and not rel.parts[0].lower() == "tests":
            name = rel.name.lower()
            if rel.suffix.lower() in OUTPUT_NAME_SUFFIXES and any(
                h in name for h in OUTPUT_NAME_HINTS
            ):
                warnings.append(
                    (
                        str(rel),
                        "name looks like saved model output; outputs belong in BigQuery, not git",
                    )
                )
        text = _read_text(full)
        if text is not None and size > LARGE_TEXT_WARN_BYTES:
            warnings.append(
                (
                    str(rel),
                    f"large text file ({size:,} bytes); make sure it is not "
                    "exported data or model output",
                )
            )
        if text is not None:
            f, w = check_content(rel, text)
            failures += [(str(rel), m) for m in f]
            warnings += [(str(rel), m) for m in w]
    return failures, warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="files to check (default: git ls-files)")
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES_DEFAULT)
    parser.add_argument("--root", default=".", help="repository root (default: .)")
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="pass when there are no files to check (default: fail)",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    paths = args.paths or tracked_files(root)
    if not paths:
        if args.allow_empty:
            print("Repo safety check: no files to check.")
            return 0
        print("Repo safety check FAILED: no files to check (is anything tracked by git?).")
        return 1
    failures, warnings = check_files(paths, root, args.max_bytes)

    for path, msg in warnings:
        print(f"WARNING  {path}: {msg}")
    for path, msg in failures:
        print(f"BLOCKED  {path}: {msg}")
    if failures:
        print(
            f"\nRepo safety check FAILED: {len(failures)} problem(s) in {len(paths)} file(s). "
            "MIMIC data, derived outputs and credentials must never be committed."
        )
        return 1
    print(f"Repo safety check passed ({len(paths)} file(s), {len(warnings)} warning(s)).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
