"""Allow only one shared results folder per split.

Two folders on the same notes can be subtracted to reveal a small count. The ledger is a small
JSON file next to the shared folders. It holds the fingerprint of the final folder for each
split and refuses a different one.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from ..notes.swaps import rules
from ..runs.status import expected_key_set


def fingerprint(manifests: dict, item_attributes, **settings) -> dict:
    """What a results folder was made from: the test set, the runs, the code, and every setting.

    It holds hashes and settings, no data. The merge code is part of it, because a change to the
    privacy rules makes a different folder.
    """
    cfgs = [m["config"] for m in manifests.values()]
    first = cfgs[0] if cfgs else {}
    attrs_hash = None
    if item_attributes is not None and len(item_attributes):
        a = item_attributes.astype(str).sort_values("item_id").reset_index(drop=True)
        attrs_hash = _table_hash(a[sorted(a.columns)])
    body = {
        "test_set": {
            k: first.get(k)
            for k in ("data_source", "split", "test_set_id", "test_set_version", "cohort_version")
        },
        "runs": sorted(
            (
                c.get("model_key"),
                rid,
                (c.get("model") or {}).get("revision"),
                c.get("prompt_hash"),
                c.get("max_input_tokens"),
                c.get("truncation"),
                c.get("blank_policy"),
            )
            for rid, c in zip(manifests, cfgs)
        ),
        "attributes_hash": attrs_hash,
        "merge_code": _code_hash(),
        "swap_rules": rules.rules_hash(),
        "keys": sorted((rid, _keys_hash(m)) for rid, m in manifests.items()),
        "settings": {
            k: (sorted(v.items()) if isinstance(v, dict) else v) for k, v in settings.items()
        },
    }
    body["hash"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
    return body


def record_final(ledger_path: str | Path, result: dict) -> tuple[bool, str]:
    """Record a final folder, or refuse it. Returns (may it be shared, message).

    The same folder can be recorded twice. A different folder for the same split is refused, even
    for a slightly changed test set, because most of its notes are the same.
    """
    if not result.get("final"):
        return False, "for a look only: not a final merge"
    fp = result["fingerprint"]
    t = fp["test_set"]
    key = f"{t.get('data_source')}|{t.get('split')}"
    path = Path(ledger_path)
    ledger = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    have = ledger.get(key)
    have_hash = have.get("hash") if isinstance(have, dict) else have
    if have_hash is not None and have_hash != fp["hash"]:
        return False, (
            "a different final folder was already shared for this split "
            f"(fingerprint {have_hash}); share only one per split, or ask "
            "the mentor before replacing it"
        )
    ledger[key] = {"hash": fp["hash"], "test_set_id": t.get("test_set_id")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return True, f"recorded as the final folder for {key} (fingerprint {fp['hash']})"


def answers_hash(rows: pd.DataFrame) -> str | None:
    """A hash of the answers themselves, so a folder with one changed answer is a new folder."""
    cols = [
        c
        for c in ("run_id", "cache_key", "status", "pred_label", "prob_self", "prob_token")
        if c in rows
    ]
    if rows.empty or "cache_key" not in cols:
        return None
    r = rows[cols].astype(str).sort_values(cols).reset_index(drop=True)
    return _table_hash(r)


def _table_hash(df: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(df, index=False).values.tobytes()
    return hashlib.sha256(values).hexdigest()[:16]


def _keys_hash(manifest: dict) -> str | None:
    keys = expected_key_set(manifest)
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()[:16] if keys else None


def _code_hash() -> str:
    """A hash of the code that scores the answers and decides what to hide."""
    package = Path(__file__).resolve().parents[1]
    files = [package / "small_cells.py", package / "config" / "study.py"]
    for folder in ("merge", "metrics", "fairness"):
        files += sorted((package / folder).rglob("*.py"))
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]
