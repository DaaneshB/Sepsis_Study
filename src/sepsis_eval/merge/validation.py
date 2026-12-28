"""Check that the runs can be merged: present, complete, and comparable."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pandas as pd

from ..config import SWAP_VARIANTS
from ..runs.status import expected_key_set
from ..storage import RunStore, latest_rows

# Runs that differ in any of these cannot be compared.
COMPARABLE_FIELDS = (
    "data_source",
    "split",
    "test_set_id",
    "cohort_version",
    "test_set_version",
    "prompt_version",
    "prompt_hash",
    "max_new_tokens",
    "summary_max_new_tokens",
    "max_input_tokens",
    "truncation",
    "blank_policy",
    "outcomes",
    "arms",
    "variants",
)


@dataclass
class ValidationReport:
    """What stops a merge (errors) and what to know about it (warnings)."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    runs: pd.DataFrame | None = None

    @property
    def ok(self) -> bool:
        return not self.errors

    def show(self, log=print) -> None:
        log("Validation: " + ("PASSED" if self.ok else f"FAILED ({len(self.errors)} problems)"))
        for e in self.errors:
            log(f"  ERROR   {e}")
        for w in self.warnings:
            log(f"  warning {w}")


def dedupe(rows: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """The latest answer per run and key, without error rows.

    Returns (rows, whether any key was answered twice).
    """
    if rows.empty:
        return rows, False
    latest = latest_rows(rows)
    answers = rows[rows["status"] != "error"]
    answered_twice = bool(answers.duplicated(["run_id", "cache_key"]).any())
    return latest[latest["status"] != "error"].reset_index(drop=True), answered_twice


def validate(
    store: RunStore, run_ids: list[str], allow_partial: bool = False
) -> tuple[ValidationReport, pd.DataFrame]:
    """Check the runs. Returns the report and the answers that count.

    allow_partial: an unfinished run becomes a warning instead of an error.
    """
    rep = ValidationReport()
    if not run_ids:
        rep.errors.append("no runs selected")
        return rep, pd.DataFrame()
    if len(set(run_ids)) != len(run_ids):
        rep.errors.append("a run id is listed more than once")
        run_ids = list(dict.fromkeys(run_ids))
    manifests = store.manifests(run_ids)
    rep.errors += [
        f"run {rid} has no manifest in this store" for rid in run_ids if rid not in manifests
    ]
    all_rows = store.read_rows([r for r in run_ids if r in manifests])
    rows, answered_twice = dedupe(all_rows)
    if answered_twice:
        rep.warnings.append(
            "duplicate answer rows were dropped (same run and key written "
            "twice, e.g. the same model run in two tabs)"
        )
    info = []
    for rid, manifest in manifests.items():
        run = _run_info(rid, manifest, all_rows[all_rows["run_id"] == rid])
        info.append(run)
        rep.warnings += _run_warnings(rid, manifest, run)
        if not run["complete"]:
            msg = (
                f"{rid}: incomplete, some answers are missing or still have errors "
                "(run the model again to resume; run_status shows the counts)"
            )
            (rep.warnings if allow_partial else rep.errors).append(msg)
    rep.runs = pd.DataFrame(info)
    _compare_runs(rep, manifests)
    return rep, _current_rows(rows, manifests)


def _run_info(rid: str, manifest: dict, rows: pd.DataFrame) -> dict:
    """One line about a run: its model, its progress, and where it ran."""
    cfg = manifest.get("config", {})
    model = cfg.get("model", {})
    sessions = manifest.get("sessions", [])
    environments = [s.get("environment", {}) for s in sessions]
    latest = latest_rows(rows)
    want = expected_key_set(manifest)
    if want is not None:
        latest = latest[latest["cache_key"].isin(want)]
    answered = int((latest["status"] != "error").sum()) if len(latest) else 0
    pending = int((latest["status"] == "error").sum()) if len(latest) else 0
    expected = len(want) if want is not None else int(manifest.get("expected_keys") or 0)
    return {
        "run_id": rid,
        "model": cfg.get("model_key"),
        "hf_id": model.get("hf_id"),
        "revision": model.get("revision"),
        "quant": model.get("quant"),
        "split": cfg.get("split"),
        "data_source": cfg.get("data_source"),
        "expected": expected,
        "answered": answered,
        "errors_pending": pending,
        "complete": expected > 0 and answered >= expected and pending == 0,
        "sessions": len(sessions),
        "git_sha": ",".join(s[:10] for s in _commits(sessions)) or None,
        "git_dirty": any(e.get("git_dirty") for e in environments),
        "gpus": ",".join(sorted({str(e.get("gpu")) for e in environments})),
        "first_started": min((s.get("started_at") or "") for s in sessions) if sessions else None,
        "last_ended": max((s.get("ended_at") or "") for s in sessions) if sessions else None,
    }


def _commits(sessions: list[dict]) -> list[str]:
    return sorted({s.get("environment", {}).get("git_sha") for s in sessions} - {None})


def _run_warnings(rid: str, manifest: dict, run: dict) -> list[str]:
    out = []
    sessions = manifest.get("sessions", [])
    if not run["revision"]:
        out.append(f"{rid}: model revision not pinned (pilot only, not for the manuscript)")
    if run["git_dirty"]:
        out.append(f"{rid}: ran on uncommitted code (not for the manuscript)")
    n_commits = len(_commits(sessions))
    if n_commits > 1:
        out.append(f"{rid}: sessions ran on {n_commits} different commits")
    # A "keys_updated" session asked nothing, so its packages do not matter.
    asked = [s for s in sessions if s.get("status") != "keys_updated"]
    for lib in ("transformers", "torch", "bitsandbytes"):
        versions = {(s.get("environment", {}).get("packages") or {}).get(lib) for s in asked}
        if len(versions) > 1:
            out.append(
                f"{rid}: sessions used different {lib} versions {sorted(map(str, versions))}"
            )
    loaded = {s.get("loaded_dtype") for s in asked} - {None}
    if len(loaded) > 1:
        out.append(f"{rid}: sessions loaded the weights as different types {sorted(loaded)}")
    if any(s.get("health_check") and not s["health_check"].get("passed") for s in sessions):
        out.append(f"{rid}: a session ran after a failed health check (force=True)")
    return out


def _current_rows(rows: pd.DataFrame, manifests: dict) -> pd.DataFrame:
    """Drop answers whose key the run's latest session no longer lists."""
    if rows.empty:
        return rows
    keep = pd.Series(True, index=rows.index)
    for rid, manifest in manifests.items():
        want = expected_key_set(manifest)
        if want is not None:
            keep &= ~((rows["run_id"] == rid) & ~rows["cache_key"].isin(want))
    return rows[keep].reset_index(drop=True)


def _compare_runs(rep: ValidationReport, manifests: dict) -> None:
    """Add an error or a warning for everything that differs between runs."""
    configs = {rid: m.get("config", {}) for rid, m in manifests.items()}
    if len(configs) > 1:
        for f in COMPARABLE_FIELDS:
            values = {json.dumps(c.get(f), sort_keys=True) for c in configs.values()}
            if len(values) > 1:
                rep.errors.append(
                    f"runs differ in {f!r}: {sorted(values)}; results are not comparable"
                )
    for rid, c in configs.items():
        variants = c.get("variants") or ()
        if set(variants) & set(SWAP_VARIANTS) and "original" not in variants:
            rep.errors.append(f"{rid}: the swap versions need the original note too")
    if rep.runs.empty:
        return
    models = rep.runs["model"].tolist()
    repeated = sorted({m for m in models if models.count(m) > 1})
    if repeated:
        rep.errors.append(f"more than one run for {repeated}; pass one run id per model")
    if "fake" in set(rep.runs["data_source"]):
        rep.warnings.append("FAKE data: demo results only")
    types = {str(c.get("compute_dtype") or "unknown").split("-")[-1] for c in configs.values()}
    if len(types) > 1:
        rep.warnings.append(
            f"models ran with different number formats {sorted(types)}; use one GPU type for all"
        )
    if len(set(rep.runs["git_sha"].dropna())) > 1:
        rep.warnings.append(
            "runs were made on different commits; check nothing that changes "
            "answers changed between them"
        )
