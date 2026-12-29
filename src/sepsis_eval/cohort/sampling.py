"""The fixed test set (Step 6): balanced, seeded, and the same for every model and arm.

Each stay goes to dev or test once, by a seeded hash of its id, before any sampling. A note
used to settle prompts on dev can then never appear in test for another outcome. The result
is saved once as sepsis.test_set_v1.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from ..config import EVEN_SPLITS, OUTCOMES


def assign_split(item_ids, dev_frac: float, seed: int) -> pd.Series:
    """Dev or test for each id. Row order does not matter."""

    def u(iid):
        h = hashlib.sha256(f"{seed}:{iid}".encode()).hexdigest()
        return int(h[:12], 16) / float(16**12)

    ids = pd.Series(list(item_ids)).astype(str)
    return pd.Series(["dev" if u(i) < dev_frac else "test" for i in ids], index=ids.values)


def make_test_set(
    cohort: pd.DataFrame,
    n_per_class: dict[str, int] | int,
    dev_frac: float,
    seed: int,
    outcomes=OUTCOMES,
    id_col: str = "item_id",
    label_fmt: str = "label_{}",
) -> pd.DataFrame:
    """A long table: item_id, outcome, split, label.

    cohort: one row per stay, with `id_col` and a 0/1 column per outcome.
    n_per_class: positives per outcome and split, with as many negatives. An int applies to both
    splits; {"dev": 50, "test": 400} sets them apart. A class with too few stays limits both.
    An outcome in config.EVEN_SPLITS takes half of each class from either side of a second
    label: half of the deaths, and half of the survivors, have a sepsis code.
    """
    if isinstance(n_per_class, int):
        n_per_class = {"dev": n_per_class, "test": n_per_class}
    split = assign_split(cohort[id_col], dev_frac, seed)
    base = cohort.assign(_item=cohort[id_col].astype(str))
    base["split"] = base["_item"].map(split)
    out = []
    for o in outcomes:
        col = label_fmt.format(o)
        for s, n in n_per_class.items():
            pool = base[(base["split"] == s) & base[col].notna()].sort_values("_item")
            groups = _sampling_groups(pool, o, col)
            k = min(n * 2 // len(groups), *(len(g) for g in groups))
            pick = pd.concat([g.sample(k, random_state=seed) for g in groups])
            out.append(
                pd.DataFrame(
                    {
                        "item_id": pick["_item"].values,
                        "outcome": o,
                        "split": s,
                        "label": pick[col].astype(int).values,
                    }
                )
            )
    res = pd.concat(out, ignore_index=True)
    return res.sort_values(["split", "outcome", "item_id"]).reset_index(drop=True)


def _sampling_groups(pool: pd.DataFrame, outcome: str, label: str) -> list[pd.DataFrame]:
    """The groups that give equal numbers of stays: the two classes, or four for a split outcome."""
    classes = [pool[pool[label] == 1], pool[pool[label] == 0]]
    if outcome not in EVEN_SPLITS:
        return classes
    second = EVEN_SPLITS[outcome]
    return [c[c[second] == v] for c in classes for v in (1, 0)]


def check_test_set(test_set: pd.DataFrame, cohort: pd.DataFrame, n_per_class: dict) -> None:
    """Stop before a wrong test set is saved, because it is saved only once.

    Every class must have its full number of stays, and an outcome in config.EVEN_SPLITS must have
    half of each class on either side of its second label.
    """
    for (outcome, split), rows in test_set.groupby(["outcome", "split"]):
        want = n_per_class[split]
        sizes = rows["label"].value_counts()
        if sizes.get(0, 0) != want or sizes.get(1, 0) != want:
            raise ValueError(f"{outcome}, {split}: a class does not have {want} stays")
        if outcome in EVEN_SPLITS:
            second = cohort.set_index(cohort["item_id"].astype(str))[EVEN_SPLITS[outcome]]
            halves = rows.groupby(["label", rows["item_id"].map(second)]).size()
            if len(halves) != 4 or (halves != want // 2).any():
                raise ValueError(f"{outcome}, {split}: not split evenly by {EVEN_SPLITS[outcome]}")
