"""Run one model, or several in turn, over the test set.

One run is one model on one split with one set of settings. Its id comes from those settings,
so the same call resumes the run: stored answers are skipped and only missing ones are asked.
"""

from __future__ import annotations

import pandas as pd

from ..config import SWAP_VARIANTS, RunConfig, resolve_models
from ..llm.base import BaseModel
from ..llm.health import health_check
from ..llm.huggingface import compute_dtype_for, load_model
from ..notes.swaps import rules
from ..storage import RunStore, new_session_id, now_iso
from .environment import environment
from .execution import Session
from .planning import (
    RunContext,
    apply_limit,
    check_tasks,
    expected_keys,
    generation_settings,
    select_tasks,
    test_set_id,
)


def run_model(
    cfg: RunConfig,
    tasks: pd.DataFrame,
    store: RunStore,
    model: BaseModel | None = None,
    model_factory=load_model,
    run_health_check: bool = True,
    force: bool = False,
    log=print,
) -> dict:
    """Run or resume one model. Returns a summary of this session, counts only.

    model: an already loaded model. Without one, `model_factory` loads it and it is unloaded
    at the end. force: carry on after a failed health check.
    """
    full = _checked_tasks(cfg, tasks, store)
    cfg.test_set_id = test_set_id(full)
    if not cfg.compute_dtype:
        cfg.compute_dtype = "fake" if cfg.data_source == "fake" else compute_dtype_for(cfg.model)
    ctx = RunContext(cfg, cfg.run_id, new_session_id(), generation_settings(cfg))
    all_keys = {k[0] for k in expected_keys(full, ctx)}
    sub = apply_limit(full, cfg.limit)
    done = store.done_keys(ctx.run_id)
    todo = {k[0] for k in expected_keys(sub, ctx)} - done
    summary = {
        "model": cfg.model_key,
        "run_id": ctx.run_id,
        "session_id": ctx.session_id,
        "expected": len(all_keys),
        "already_done": len(done & all_keys),
        "todo_this_session": len(todo),
        "ok": 0,
        "unparsed": 0,
        "error": 0,
        "truncated_notes": 0,
        "status": "nothing_to_do",
    }
    record = _session_record(ctx, all_keys)
    if not todo:
        log(
            f"[{cfg.model_key}] nothing to do: {summary['already_done']}/{summary['expected']} "
            f"answers already stored for run {ctx.run_id}"
        )
        if _keys_changed(store, ctx.run_id, record):
            store.write_session(ctx.run_id, dict(record, status="keys_updated", ended_at=now_iso()))
            summary["status"] = "keys_updated"
        return summary

    owns_model = model is None
    if owns_model:
        log(
            f"[{cfg.model_key}] loading {cfg.model.hf_id} "
            f"(revision {cfg.model.revision or 'UNPINNED'})"
        )
        model = model_factory(cfg.model)
    record |= {
        "started_at": now_iso(),
        "generation_config": getattr(model, "generation_config_dict", lambda: None)(),
        "loaded_dtype": getattr(model, "loaded_dtype", None),
    }
    try:
        if run_health_check:
            _check_health(model, ctx, store, record, force, log)
        store.write_session(ctx.run_id, record)
        Session(model, ctx, store, todo, summary, log).run(sub)
        missing = all_keys - store.done_keys(ctx.run_id)
        summary["status"] = "partial" if missing else "completed"
    except KeyboardInterrupt:
        summary["status"] = "interrupted"
        raise
    except Exception:
        summary["status"] = "failed"
        raise
    finally:
        if record["status"] == "running":
            _close_session(store, ctx, record, summary, log)
        if owns_model:
            model.unload()
    log(
        f"[{cfg.model_key}] {summary['status']}: {summary['ok']} ok, {summary['unparsed']} "
        f"unparsed, {summary['error']} errors this session"
    )
    return summary


def run_models(
    models,
    tasks: pd.DataFrame,
    store: RunStore,
    base: RunConfig,
    model_factory=load_model,
    stop_on_error: bool = False,
    log=print,
    **run_kw,
) -> pd.DataFrame:
    """Run each model in turn and return one summary row per model.

    One model failing does not stop the others, unless `stop_on_error` is set.
    """
    rows = []
    for key in resolve_models(models):
        cfg = base.with_model(key)
        try:
            rows.append(
                run_model(cfg, tasks, store, model_factory=model_factory, log=log, **run_kw)
            )
        except KeyboardInterrupt:
            log(f"[{key}] interrupted; run the cell again to resume")
            raise
        except Exception as e:  # noqa: BLE001
            log(f"[{key}] stopped: {type(e).__name__}: {e}")
            rows.append({"model": key, "run_id": None, "status": f"failed: {type(e).__name__}"})
            if stop_on_error:
                raise
    return pd.DataFrame(rows)


def _checked_tasks(cfg: RunConfig, tasks: pd.DataFrame, store: RunStore) -> pd.DataFrame:
    """This run's tasks, once the settings, the tasks, and the store have passed their checks."""
    check_tasks(tasks)
    cfg.validate()
    if set(cfg.variants) & set(SWAP_VARIANTS) and "original" not in cfg.variants:
        raise ValueError("the swap versions need the original note in VARIANTS too")
    if cfg.data_source == "mimic" and not store.approved_for_mimic:
        raise PermissionError("MIMIC runs must write to BigQueryStore (data stays in BigQuery)")
    full = select_tasks(tasks, cfg)
    if full.empty:
        raise ValueError(f"no tasks for split={cfg.split!r} and outcomes {cfg.outcomes}")
    return full


def _session_record(ctx: RunContext, all_keys: set) -> dict:
    """What this session is about to do. It is saved with the run."""
    cfg = ctx.cfg
    uses_swaps = set(cfg.variants) & set(SWAP_VARIANTS)
    return {
        "session_id": ctx.session_id,
        "started_at": now_iso(),
        "ended_at": None,
        "status": "running",
        "config": cfg.hashed_fields(),
        "config_hash": cfg.config_hash(),
        "expected_keys": len(all_keys),
        "expected_key_list": sorted(all_keys),
        "swap_rules": rules.rules_hash() if uses_swaps else None,
        "limit": cfg.limit,
        "environment": environment(),
        "health_check": None,
        "counts": {},
    }


def _keys_changed(store: RunStore, run_id: str, record: dict) -> bool:
    """True when the swap rules changed but no note did.

    The session is then recorded without asking anything, so the merge sees that the run is
    up to date.
    """
    manifest = store.manifests([run_id]).get(run_id, {})
    last = next(
        (s for s in reversed(manifest.get("sessions", [])) if s.get("expected_key_list")), None
    )
    return last is not None and (
        last.get("swap_rules") != record["swap_rules"]
        or sorted(last["expected_key_list"]) != record["expected_key_list"]
    )


def _check_health(
    model: BaseModel, ctx: RunContext, store: RunStore, record: dict, force: bool, log
) -> None:
    key = ctx.cfg.model_key
    result = health_check(model, max(ctx.cfg.max_new_tokens, 64))
    record["health_check"] = result
    log(
        f"[{key}] health check {'passed' if result['passed'] else 'FAILED'} "
        f"{result['problems'] or ''}\n"
        f"[{key}] answer about an invented patient with a broken wrist: {result['answer']}"
    )
    if not result["passed"] and not force:
        record["status"] = "failed_health_check"
        record["ended_at"] = now_iso()
        store.write_session(ctx.run_id, record)
        raise RuntimeError(f"{key} failed the health check: {result['problems']}")


def _close_session(store: RunStore, ctx: RunContext, record: dict, summary: dict, log) -> None:
    record["status"] = summary["status"]
    record["ended_at"] = now_iso()
    record["counts"] = {k: summary[k] for k in ("ok", "unparsed", "error", "truncated_notes")}
    try:
        store.write_session(ctx.run_id, record)
    except Exception as e:  # noqa: BLE001 - never hide the original error
        log(f"[{ctx.cfg.model_key}] could not write the session record: {e}")
