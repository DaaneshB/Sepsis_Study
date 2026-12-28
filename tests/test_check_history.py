"""Tests for scripts/check_history.py, the guard over every file version in a commit range.

Builds throwaway git repos in tmp_path. Every file is invented.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")

_SPEC = importlib.util.spec_from_file_location(
    "check_history", Path(__file__).resolve().parents[1] / "scripts" / "check_history.py"
)
hist = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hist)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "r"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.name", "Test")
    _git(r, "config", "user.email", "test@example.com")
    _git(r, "config", "commit.gpgsign", "false")
    (r / "a.py").write_text("x = 1\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "base")
    _git(r, "checkout", "-q", "-b", "feature")
    return r


def _commit(repo: Path, msg: str, write=None, remove=None, rename=None):
    for rel, content in (write or {}).items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        _git(repo, "add", "-f", "--", rel)
    for rel in remove or []:
        _git(repo, "rm", "-q", "--", rel)
    if rename:
        _git(repo, "mv", rename[0], rename[1])
    _git(repo, "commit", "-q", "-m", msg)


def _blocked(repo):
    failures, _, _ = hist.check_range(repo, "main", "HEAD")
    return {where.split(":", 1)[1] for where, _ in failures}


def test_clean_branch_passes(repo):
    _commit(repo, "code", write={"src/b.py": "y = 2\n", "docs/n.md": "# notes\n"})
    assert _blocked(repo) == set()
    assert hist.main(["--repo", str(repo), "main", "HEAD"]) == 0


def test_empty_range_passes(repo):
    assert _blocked(repo) == set()


def test_added_then_deleted_data_is_caught(repo):
    _commit(repo, "oops", write={"leak.csv": "a,b\n1,2\n"})
    _commit(repo, "remove", remove=["leak.csv"])
    assert _blocked(repo) == {"leak.csv"}
    assert hist.main(["--repo", str(repo), "main", "HEAD"]) == 1


def test_rename_to_blocked_name_is_caught(repo):
    _commit(repo, "txt", write={"notes.txt": "fake\n"})
    _commit(repo, "rename", rename=("notes.txt", "notes.csv"))
    _commit(repo, "delete", remove=["notes.csv"])
    assert "notes.csv" in _blocked(repo)


def test_non_ascii_and_space_names_are_caught(repo):
    _commit(repo, "unicode", write={"résumé.csv": "x\n", "my file.parquet": "x\n"})
    assert _blocked(repo) == {"résumé.csv", "my file.parquet"}


def test_contents_of_deleted_innocent_name_are_scanned(repo):
    key = json.dumps({"type": "service_" + "account", "private" + "_key": "fake"})
    _commit(repo, "cfg", write={"config/settings.json": key})
    _commit(repo, "delete", remove=["config/settings.json"])
    assert _blocked(repo) == {"config/settings.json"}


def test_notebook_outputs_in_an_intermediate_commit_are_caught(repo):
    dirty = json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": 1,
                    "outputs": [{"output_type": "stream", "text": "row"}],
                    "source": "x",
                }
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    )
    clean = json.dumps(
        {
            "cells": [{"cell_type": "code", "execution_count": None, "outputs": [], "source": "x"}],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    )
    _commit(repo, "dirty", write={"n.ipynb": dirty})
    _commit(repo, "clean", write={"n.ipynb": clean})
    assert _blocked(repo) == {"n.ipynb"}


def test_merge_commit_head_is_handled(repo):
    _commit(repo, "leak", write={"x.pkl": b"\x80fake"})
    _git(repo, "checkout", "-q", "main")
    (repo / "m.py").write_text("z = 3\n")
    _git(repo, "add", "m.py")
    _git(repo, "commit", "-q", "-m", "main moves on")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge feature", "feature")
    base = _git(repo, "rev-parse", "HEAD~1")  # main before the merge
    failures, _, _ = hist.check_range(repo, base, "HEAD")
    assert any(w.endswith(":x.pkl") for w, _ in failures)


# round 3 additions


def test_symlink_to_regular_file_type_change_is_scanned(repo):
    (repo / "notes.json").symlink_to("a.py")
    _git(repo, "add", "notes.json")
    _git(repo, "commit", "-q", "-m", "symlink")
    (repo / "notes.json").unlink()
    _commit(repo, "real file", write={"notes.json": "x" * 2_000_000})
    _commit(repo, "delete", remove=["notes.json"])
    assert "notes.json" in _blocked(repo)


def test_submodule_gitlink_is_blocked(repo):
    sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{sha},external_data")
    _git(repo, "commit", "-q", "-m", "add submodule")
    assert _blocked(repo) == {"external_data"}


def test_missing_base_ref_fails_with_a_clear_message(repo, capsys):
    assert hist.main(["--repo", str(repo), "origin/does-not-exist", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "base ref" in out and "Traceback" not in out


def test_all_mode_scans_every_ancestor(repo):
    _commit(repo, "oops", write={"leak.parquet": "x"})
    _commit(repo, "remove", remove=["leak.parquet"])
    assert hist.main(["--repo", str(repo), "--all", "HEAD"]) == 1
    failures, _, _ = hist.check_range(repo, None, "HEAD")
    assert {w.split(":", 1)[1] for w, _ in failures} == {"leak.parquet"}


def test_requires_base_or_all(repo):
    with pytest.raises(SystemExit):
        hist.main(["--repo", str(repo)])
