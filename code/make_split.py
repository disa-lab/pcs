"""Train/test split (70/30) of metamorphic_data_1199 for the PCS experiments.

Rows are split in *groups*, never individually: two functions share a group when they
come from the same commit (this keeps every vulnerable/fixed pair together), fix the
same CVE (e.g. backports in several commits), or are the same function (same project
and function name) changed in different commits. Otherwise near-identical code would
appear in both train and test. Groups are assigned with stratification so the
vulnerable/non-vulnerable ratio is about the same in both splits.

    python code/make_split.py      ->  data/split.csv
"""

from config import DATA

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import StratifiedGroupKFold

ROOT = DATA
OUT = DATA / "split.csv"
SEED = 42
N_FOLDS, TEST_FOLDS = 10, 3            # 3 of 10 folds -> ~30% test


def leakage_groups(meta: pd.DataFrame) -> pd.Series:
    """Union-find over shared commit, CVE and (project, function name)."""
    parent = {i: i for i in meta.index}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_seen = {}
    for i, row in meta.iterrows():
        keys = [("commit", row.commit_id), ("func", row.project, row.func_name)]
        keys += [("cve", c) for c in row.cve_list]
        for k in keys:
            if k in first_seen:
                parent[find(i)] = find(first_seen[k])
            else:
                first_seen[k] = i
    roots = pd.Series({i: find(i) for i in meta.index})
    return roots.map({r: n for n, r in enumerate(sorted(roots.unique()))})   # 0..G-1


def main():
    subset = pd.read_parquet(ROOT / "metamorphic_data_1199" / "original.parquet")
    meta = (load_dataset("arag0rn/SecVulEval", split="train").to_pandas()
            .set_index("idx").loc[subset.index, ["project", "commit_id", "cve_list", "func_name"]])
    group = leakage_groups(meta)
    y = subset["is_vulnerable"].astype(int)

    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_of = pd.Series(-1, index=subset.index)
    for k, (_, test_pos) in enumerate(folds.split(subset, y, groups=group)):
        fold_of.iloc[test_pos] = k
    split = pd.Series("train", index=subset.index).where(fold_of >= TEST_FOLDS, "test")

    out = pd.DataFrame({"split": split, "group": group, "is_vulnerable": subset["is_vulnerable"],
                        "commit_id": meta["commit_id"]})
    out.index.name = "idx"

    # checks: every group lies entirely in one split
    assert out.groupby("group")["split"].nunique().max() == 1
    for col in ("commit_id", "group"):
        assert not set(out.loc[out.split == "train", col]) & set(out.loc[out.split == "test", col])
    out.to_csv(OUT)

    for name, part in out.groupby("split", sort=False):
        print(f"{name:5s} rows={len(part):4d} ({100 * len(part) / len(out):.1f}%)  "
              f"vulnerable={part.is_vulnerable.sum():3d} ({100 * part.is_vulnerable.mean():.1f}%)  "
              f"groups={part.group.nunique()}  commits={part.commit_id.nunique()}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
