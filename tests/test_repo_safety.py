"""Tests for scripts/check_repo_safety.py, the data-leak guard. Every file is invented.

Id-, key- and token-shaped strings are built at runtime so this file itself never
trips the guard.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_repo_safety", Path(__file__).resolve().parents[1] / "scripts" / "check_repo_safety.py"
)
guard = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(guard)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _nb(cells, metadata=None):
    return json.dumps(
        {"cells": cells, "metadata": metadata or {}, "nbformat": 4, "nbformat_minor": 5}
    )


def _write(root: Path, rel: str, content: str | bytes = "x = 1\n") -> str:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content, encoding="utf-8")
    return rel


def _fail_paths(paths, root, **kw):
    failures, _ = guard.check_files(paths, root, **kw)
    return {p for p, _ in failures}


def _fake_ids(n, first_digit="1"):
    """n distinct, invented 8-digit ids with the given leading digit."""
    return [first_digit + f"{i:07d}"[::-1].replace("0", "9") for i in range(1, n + 1)]


# passes


def test_clean_code_and_docs_pass(tmp_path):
    files = [
        _write(tmp_path, "src/pkg/a.py"),
        _write(tmp_path, "docs/x.md", "# hi\n"),
        _write(tmp_path, "sql/01.sql", "SELECT 1;\n"),
        _write(tmp_path, ".env.example", "K=\n"),
        _write(tmp_path, "src/pkg/tokenizer.py"),
        _write(tmp_path, "docs/results/benchmarks.md"),
    ]
    assert _fail_paths(files, tmp_path) == set()


def test_cleared_notebook_passes(tmp_path):
    nb = _nb(
        [
            {"cell_type": "code", "execution_count": None, "outputs": [], "source": "1"},
            {"cell_type": "markdown", "source": "# t"},
        ]
    )
    assert _fail_paths([_write(tmp_path, "n.ipynb", nb)], tmp_path) == set()


@pytest.mark.parametrize(
    "rel",
    [
        "tests/fixtures/fake_notes.csv",
        "tests/fixtures/sub/f.tsv",
        "tests/fixtures/model_outputs.jsonl",
    ],
)
def test_small_invented_fixtures_are_allowed(tmp_path, rel):
    assert _fail_paths([_write(tmp_path, rel, "id,text\n1,fake note\n")], tmp_path) == set()


def test_the_repo_itself_passes():
    """Every file git would commit must pass. Ignored files (.venv/, local data/) are skipped."""
    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    ).stdout
    paths = [p for p in out.decode("utf-8").split("\0") if p]
    if not paths:
        pytest.skip("nothing to check")
    failures, _ = guard.check_files(paths, REPO_ROOT)
    assert failures == []


# name / type failures


@pytest.mark.parametrize(
    "rel",
    [
        "cohort.csv",
        "src/notes.parquet",
        "x.pkl",
        "dump.jsonl",
        "a.zip",
        "a.bz2",
        "Phase2_Guide.pptx",
        "~$Phase2_Guide.pptx",
        "book.xlsm",
        "model.safetensors",
        "m.pt",
        "x.onnx",
        "d.rds",
        "d.sas7bdat",
        "d.avro",
        "tests/fixtures/real.parquet",  # fixtures allow csv/tsv/jsonl only
    ],
)
def test_blocked_file_types_fail(tmp_path, rel):
    assert _fail_paths([_write(tmp_path, rel, "fake")], tmp_path) == {rel}


@pytest.mark.parametrize(
    "rel",
    [
        ".env",
        ".ENV",
        "service-account-prod.json",
        "application_default_credentials.json",
        "credentials.json",
        "client_secret_123.apps.json",
        "token.json",
        "my_hf_token.txt",
        "keys/server.pem",
        "server.key",
        "sepsis-llm-eval-0123456789ab.json",
    ],
)
def test_credential_files_fail(tmp_path, rel):
    assert _fail_paths([_write(tmp_path, rel, "secret")], tmp_path) == {rel}


@pytest.mark.parametrize(
    "rel",
    [
        "data/x.py",
        "DATA/x.json",
        "Data/notes.md",
        "cache/k.json",
        "outputs/r.md",
        "a/outputs/b.txt",
        "results/preds.json",
        "results_local/r.json",
        ".ipynb_checkpoints/n.ipynb",
    ],
)
def test_files_in_data_folders_fail(tmp_path, rel):
    assert _fail_paths([_write(tmp_path, rel)], tmp_path) == {rel}


def test_deleted_paths_are_still_name_checked(tmp_path):
    assert _fail_paths(["data/gone.csv"], tmp_path) == {"data/gone.csv"}


def test_windows_style_paths_are_normalised(tmp_path):
    _write(tmp_path, "data/x.py")
    assert _fail_paths(["data\\x.py"], tmp_path) == {"data/x.py"}


# size


def test_large_file_fails(tmp_path):
    rel = _write(tmp_path, "big.txt", b"a" * 2_000_000)
    assert _fail_paths([rel], tmp_path) == {rel}
    assert _fail_paths([rel], tmp_path, max_bytes=3_000_000) == set()


def test_fixtures_have_a_small_size_cap(tmp_path):
    rel = _write(tmp_path, "tests/fixtures/big.csv", "a,b\n" + "x,y\n" * 20_000)
    assert _fail_paths([rel], tmp_path) == {rel}


# notebooks


def test_notebook_with_outputs_fails(tmp_path):
    nb = _nb(
        [
            {
                "cell_type": "code",
                "execution_count": 3,
                "outputs": [{"output_type": "stream", "text": "row"}],
                "source": "x",
            }
        ]
    )
    failures, _ = guard.check_files([_write(tmp_path, "n.ipynb", nb)], tmp_path)
    msgs = " ".join(m for _, m in failures)
    assert "outputs" in msgs and "execution count" in msgs


def test_notebook_attachments_and_widgets_fail(tmp_path):
    nb = _nb(
        [
            {
                "cell_type": "markdown",
                "source": "![x](attachment:a.png)",
                "attachments": {"a.png": {"image/png": "AAAA"}},
            }
        ],
        metadata={"widgets": {"state": {}}},
    )
    failures, _ = guard.check_files([_write(tmp_path, "n.ipynb", nb)], tmp_path)
    msgs = " ".join(m for _, m in failures)
    assert "attachments" in msgs and "widget" in msgs


def test_unreadable_notebook_fails(tmp_path):
    assert _fail_paths([_write(tmp_path, "bad.ipynb", "{not json")], tmp_path) == {"bad.ipynb"}


# content: secrets


def test_service_account_key_content_fails(tmp_path):
    key = json.dumps({"type": "service_" + "account", "private" + "_key": "-----BEGIN-----"})
    assert _fail_paths([_write(tmp_path, "config/settings.json", key)], tmp_path) == {
        "config/settings.json"
    }


def test_hf_token_in_code_fails(tmp_path):
    token = "hf" + "_" + "A1b2C3d4" * 5
    assert _fail_paths([_write(tmp_path, "src/x.py", f'TOKEN = "{token}"\n')], tmp_path) == {
        "src/x.py"
    }


@pytest.mark.parametrize("prefix", ["ghp", "github" + "_pat"])
def test_github_token_in_code_fails(tmp_path, prefix):
    token = prefix + "_" + "A1b2C3d4" * 5
    assert _fail_paths([_write(tmp_path, "src/x.py", f'TOKEN = "{token}"\n')], tmp_path) == {
        "src/x.py"
    }


# content: MIMIC-style ids


def test_mimic_shaped_rows_in_fixture_fail(tmp_path):
    rows = ["subject_id,hadm_id,note_id,text"]
    for s, h in zip(_fake_ids(3, "1"), _fake_ids(3, "2")):
        rows.append(f"{s},{h},{s}-DS-1,fake")
    rel = _write(tmp_path, "tests/fixtures/notes.csv", "\n".join(rows) + "\n")
    assert _fail_paths([rel], tmp_path) == {rel}


@pytest.mark.parametrize("rel", ["docs/x.md", "notes.txt", "README"])
def test_many_mimic_style_ids_elsewhere_warn_but_do_not_fail(tmp_path, rel):
    # hadm/stay-shaped ids, two per line: the per-file count must still catch them
    lines = [f"{s} {h}" for s, h in zip(_fake_ids(3, "2"), _fake_ids(3, "3"))]
    failures, warnings = guard.check_files([_write(tmp_path, rel, "\n".join(lines))], tmp_path)
    assert failures == [] and len(warnings) == 1


def test_a_single_id_or_dates_do_not_warn(tmp_path):
    rel = _write(tmp_path, "docs/n.md", "subject_id < " + "1" + "0000100" + " on 2026-12-09\n")
    _, warnings = guard.check_files([rel], tmp_path)
    assert warnings == []


# CLI


def test_main_exit_codes(tmp_path, capsys):
    ok = _write(tmp_path, "a.py")
    bad = _write(tmp_path, "b.csv", "x")
    assert guard.main(["--root", str(tmp_path), ok]) == 0
    assert guard.main(["--root", str(tmp_path), ok, bad]) == 1
    assert "FAILED" in capsys.readouterr().out


def test_main_fails_when_nothing_is_tracked(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    assert guard.main(["--root", str(tmp_path)]) == 1
    assert guard.main(["--root", str(tmp_path), "--allow-empty"]) == 0


# round 2 additions


@pytest.mark.parametrize(
    "rel",
    [
        "a.tgz",
        "a.rar",
        "m.joblib",
        "d.sqlite3",
        "deck.ppt",
        "memo.doc",
        "b.xlsb",
        "s.ods",
        "x.dat",
        "x.mat",
        "a.lz4",
    ],
)
def test_more_blocked_file_types_fail(tmp_path, rel):
    assert _fail_paths([_write(tmp_path, rel, "fake")], tmp_path) == {rel}


def test_utf16_text_is_content_scanned(tmp_path):
    rows = "\n".join(f"{s},{h}" for s, h in zip(_fake_ids(3, "1"), _fake_ids(3, "2")))
    rel = _write(tmp_path, "tests/fixtures/export.csv", rows.encode("utf-16"))
    assert _fail_paths([rel], tmp_path) == {rel}


@pytest.mark.parametrize("rel", ["src/preds.json", "notebooks/model_outputs.txt"])
def test_model_output_looking_names_warn(tmp_path, rel):
    failures, warnings = guard.check_files([_write(tmp_path, rel, "{}")], tmp_path)
    assert failures == [] and len(warnings) == 1


def test_large_text_file_warns(tmp_path):
    rel = _write(tmp_path, "docs/big.md", "word " * 60_000)
    failures, warnings = guard.check_files([rel], tmp_path)
    assert failures == [] and any("large text" in m for _, m in warnings)


def test_dense_mimic_style_ids_outside_fixtures_fail(tmp_path):
    lines = [f"{s},{h}" for s, h in zip(_fake_ids(30, "1"), _fake_ids(30, "2"))]
    rel = _write(tmp_path, "notes.txt", "\n".join(lines))
    assert _fail_paths([rel], tmp_path) == {rel}
