"""Deduplicated, label-balanced datasets with fresh 70/30 splits.

80% of the 1,199 functions have a near-identical twin with the opposite label (section 22). Here
near-identical functions are clustered and exactly one function per cluster is kept, so no function has
a near-duplicate left in the data. The kept functions are pooled (the old train/test split is ignored)
and split again 70/30. Which member of a cluster is kept is arbitrary, so this is repeated for N_SEEDS
seeds; the evaluation reports the mean and range over seeds.

Near-duplicates: more than SIM of the (stripped, non-empty) lines match (difflib ratio), any commit,
any labels. Clusters are the connected components of this relation.
Balance: a cluster with both labels may give a function of either label; these clusters are assigned
labels at random so that the kept functions are as close to 50/50 as possible.
Split: grouped (leakage groups of make_split.py, merged with the clusters) and stratified, as in
make_split.py, so both sides stay about 50/50.

Seed DATA_SEED is also saved as a dataset: the 9 files of metamorphic_data_1199 (original and the 8 MR
versions) restricted to its functions, with a `split` column, in metamorphic_data_dedup/.

    python code/make_dedup.py      ->  data/dedup/split_s00.csv ... split_s19.csv (the paper uses seed 0: 658 functions),
                                                 metamorphic_data_dedup/<version>.parquet
"""
import argparse
import difflib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from evaluate import VERSIONS
from config import DATA

ROOT = DATA
OUT = DATA / "dedup"
N_FOLDS = 10             # as in make_split.py; default 3 of 10 folds -> ~30% test
SIM = 0.8
PREFILTER = 0.4          # Jaccard overlap of the line sets; keeps every pair above SIM (checked)
N_SEEDS = 20
DATA_SEED = 0            # the split saved as metamorphic_data_dedup/
DATA_OUT = ROOT / "metamorphic_data_dedup"


def components(nodes, edges) -> pd.Series:
    """Union-find; returns component id 0..C-1 per node."""
    parent = {i: i for i in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    roots = pd.Series({i: find(i) for i in nodes})
    return roots.map({r: n for n, r in enumerate(sorted(roots.unique()))})


def near_duplicates(code: pd.Series) -> list[tuple[int, int]]:
    lines = {i: [l.strip() for l in c.splitlines() if l.strip()] for i, c in code.items()}
    sets = {i: frozenset(v) for i, v in lines.items()}
    idx, edges = list(code.index), []
    for a, i in enumerate(idx):
        for j in idx[a + 1:]:
            if (len(sets[i] & sets[j]) / max(1, len(sets[i] | sets[j])) >= PREFILTER
                    and difflib.SequenceMatcher(None, lines[i], lines[j], autojunk=False).ratio() > SIM):
                edges.append((i, j))
    return edges


def select(cluster: pd.Series, y: pd.Series, rng) -> list[int]:
    """One function per cluster, labels as balanced as possible."""
    mixed = [c for c, g in y.groupby(cluster) if g.nunique() == 2]
    fixed = y.groupby(cluster).first().drop(mixed)
    n_vul = int(np.clip(round((len(fixed) + len(mixed)) / 2 - fixed.sum()), 0, len(mixed)))
    label = fixed.to_dict() | dict(zip(rng.permutation(mixed), [1] * n_vul + [0] * (len(mixed) - n_vul)))
    return sorted(int(rng.choice(m[y[m] == label[c]])) for c, m in
                  ((c, cluster.index[cluster == c]) for c in sorted(label)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-share", type=int, default=70, choices=range(10, 100, 10), help="percent train")
    share = ap.parse_args().train_share
    test_folds = N_FOLDS - share // 10
    out_dir = OUT if share == 70 else OUT.with_name(f"dedup_train{share}")
    old = pd.read_csv(ROOT / "split.csv", index_col="idx").sort_index()
    code = pd.read_parquet(ROOT / "metamorphic_data_1199" / "original.parquet").sort_index().func_body
    y = old.is_vulnerable.astype(int)
    edges = near_duplicates(code)
    cluster = components(old.index, edges)
    # leakage groups and clusters merged, so the split never separates related functions
    group = components(old.index, edges + [(a, b) for _, g in old.groupby("group") for a, b in zip(g.index, g.index[1:])])
    sizes = cluster.value_counts()
    print(f"{len(edges)} near-duplicate pairs (> {SIM:.0%} of lines match); {len(sizes)} clusters "
          f"({(sizes > 1).sum()} with more than one function, largest {sizes.max()}); "
          f"{y.groupby(cluster).nunique().eq(2).sum()} clusters contain both labels")

    out_dir.mkdir(exist_ok=True)
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(seed)
        keep = select(cluster, y, rng)
        yk, gk = y[keep], group[keep]
        folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        fold_of = pd.Series(-1, index=keep)
        for k, (_, test_pos) in enumerate(folds.split(yk, yk, groups=gk)):
            fold_of.iloc[test_pos] = k
        out = pd.DataFrame({"split": np.where(fold_of < test_folds, "test", "train"), "group": gk,
                            "cluster": cluster[keep], "is_vulnerable": old.is_vulnerable[keep],
                            "commit_id": old.commit_id[keep]}, index=pd.Index(keep, name="idx"))

        # checks: one function per cluster; every group and commit lies entirely in one split
        assert out.cluster.is_unique and len(out) == len(sizes)
        assert out.groupby("group")["split"].nunique().max() == 1
        assert not set(out.commit_id[out.split == "train"]) & set(out.commit_id[out.split == "test"])
        out.to_csv(out_dir / f"split_s{seed:02d}.csv")
        print(f"seed {seed:2d}: " + "  ".join(
            f"{name} {len(p)} ({p.is_vulnerable.sum()} vul, {100 * p.is_vulnerable.mean():.1f}%)"
            for name in ("train", "test") for p in [out[out.split == name]]))
    print(f"wrote {out_dir}/split_s00.csv ... split_s{N_SEEDS - 1:02d}.csv")
    if share != 70:
        return

    split = pd.read_csv(OUT / f"split_s{DATA_SEED:02d}.csv", index_col="idx").split
    DATA_OUT.mkdir(exist_ok=True)
    for v in VERSIONS:
        d = pd.read_parquet(ROOT / "metamorphic_data_1199" / f"{v}.parquet").loc[split.index]
        d.assign(split=split).to_parquet(DATA_OUT / f"{v}.parquet")
    print(f"wrote {DATA_OUT}/ ({len(VERSIONS)} versions, {len(split)} functions, seed {DATA_SEED})")


if __name__ == "__main__":
    main()
