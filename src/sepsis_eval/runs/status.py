"""How far each run has got."""

from __future__ import annotations

import pandas as pd

from ..config import MODELS, SUMMARY_OUTCOME
from ..notes import swaps
from ..storage import RunStore, latest_rows


def expected_key_set(manifest: dict) -> set | None:
    """The keys the run needs, from its latest session.

    After a change to the swap rules, the next session lists the new keys, and answers to the
    old ones stop counting.
    """
    for s in reversed(manifest.get("sessions", [])):
        if s.get("expected_key_list"):
            return set(s["expected_key_list"])
    return None


def run_status(store: RunStore, run_ids: list[str] | None = None) -> pd.DataFrame:
    """One row per run: how many answers it has, and whether it is complete.

    Keep this table in Colab. `expected` and `answered` include how many notes each swap changed,
    which can be 1 to 10.
    """
    manifests = store.manifests(run_ids)
    if not manifests:
        return pd.DataFrame(
            columns=[
                "run_id",
                "model",
                "split",
                "data_source",
                "expected",
                "answered",
                "unparsed",
                "errors_pending",
                "complete",
                "sessions",
                "last_status",
                "swap_rules_current",
            ]
        )
    rows_df = store.read_rows(list(manifests))
    out = []
    for rid, m in manifests.items():
        r = rows_df[rows_df["run_id"] == rid]
        latest = latest_rows(r)
        want = expected_key_set(m)
        if want is not None:
            latest = latest[latest["cache_key"].isin(want)]
        good = latest[latest["status"] != "error"]
        expected = len(want) if want is not None else (m.get("expected_keys") or 0)
        cfg = m.get("config", {})
        out.append(
            {
                "run_id": rid,
                "model": cfg.get("model_key"),
                "split": cfg.get("split"),
                "data_source": cfg.get("data_source"),
                "expected": expected,
                "answered": int(len(good)),
                "unparsed": int((good["status"] == "unparsed").sum()),
                "errors_pending": int((latest["status"] == "error").sum()),
                "complete": bool(expected) and len(good) >= expected,
                "sessions": len(m.get("sessions", [])),
                "last_status": m["sessions"][-1].get("status") if m.get("sessions") else None,
                # False when the swap rules changed after the run's last session. The
                # model then has to run again before the merge.
                "swap_rules_current": not swaps.stale_rules(m),
            }
        )
    return pd.DataFrame(out)


def sample_answers(store: RunStore, run_id: str, n: int = 5, seed: int = 0) -> pd.DataFrame:
    """A few answers on original notes, to read by hand on the dev split.

    The quotes come from notes. Keep this table in Colab and clear it before saving.
    """
    rows = latest_rows(store.read_rows([run_id], include_text=True))
    rows = rows[
        (rows["outcome"] != SUMMARY_OUTCOME)
        & (rows["variant"] == "original")
        & (rows["status"] != "error")
    ].sort_values("cache_key")
    columns = ["model_key", "outcome", "arm", "label_true", "pred_label", "prob_self", "raw_output"]
    return rows.sample(min(n, len(rows)), random_state=seed)[columns].reset_index(drop=True)


def latest_runs(store: RunStore, split: str, data_source: str) -> list[str]:
    """The most recent run of each model for this split and data source."""
    best: dict[str, tuple[str, str]] = {}
    for rid, m in store.manifests().items():
        cfg = m.get("config", {})
        if cfg.get("split") != split or cfg.get("data_source") != data_source:
            continue
        started = max((s.get("started_at") or "") for s in m.get("sessions", [{}]))
        key = cfg.get("model_key")
        if key not in best or started > best[key][0]:
            best[key] = (started, rid)
    order = {k: i for i, k in enumerate(MODELS)}
    return [best[k][1] for k in sorted(best, key=lambda k: order.get(k, 99))]
