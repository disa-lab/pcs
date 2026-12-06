"""Vulnerability-classification test set (Sec. 5.5): 308 SecVulEval functions disjoint from the calibration pool.

    python code/make_fresh.py      ->  data/metamorphic_data_fresh/<version>.parquet (9 versions),
                                       data/fresh_set.csv (idx, label, leakage group, changed MRs)
    Needs data/metamorphic_data/ (all SecVulEval functions and their variants, built by
    build_secvuleval_variants.ipynb) and the SecVulEval dataset from Hugging Face.

SecVulEval functions not among the 1,199, with a local CWE type (subset_cwe.LOCAL), <= SHORT lines, changed by at
least MIN_CHANGED of the 5 rewriting MRs; near-duplicates (> 80% of lines) and leakage-group mates of the 1,199
removed; one function per near-duplicate cluster and per leakage group; balanced random sample of up to
N_PER_CLASS per label. MR versions from metamorphic_data/, plus the two insertions generated with refactor_c.py
exactly as for the 1,199 (seed = idx). Every version file has a `changed` column.
"""

import numpy as np
import pandas as pd
from datasets import load_dataset

from evaluate import ROOT, VERSIONS
from make_dedup import PREFILTER, SIM, components
from common import LOCAL, SHORT
from config import DATA
from refactor_c import refactor_code

REWRITES = ["add_braces", "swap_if_else", "flip_comparisons", "explicit_conditions", "rename_variables"]
INSERTIONS = {"comment_insertion": "insert_comments", "dead_code_insertion": "insert_dead_code"}
MIN_CHANGED, N_PER_CLASS, SEED = 4, 200, 0
OUT = ROOT / "metamorphic_data_fresh"
TABLE = DATA / "fresh_set.csv"


def lines_of(code: str) -> list[str]:
    return [l.strip() for l in code.splitlines() if l.strip()]


def near_pairs(a: dict, b: dict, same: bool) -> list[tuple[int, int]]:
    """Pairs (i in a, j in b) with > SIM of lines matching (difflib ratio), Jaccard prefilter as make_dedup."""
    import difflib
    sets_a, sets_b = {i: frozenset(v) for i, v in a.items()}, {j: frozenset(v) for j, v in b.items()}
    ids_b, out = list(b), []
    for n, i in enumerate(a):
        for j in (ids_b[n + 1:] if same else ids_b):
            u = len(sets_a[i] | sets_b[j])
            if (u and len(sets_a[i] & sets_b[j]) / u >= PREFILTER
                    and difflib.SequenceMatcher(None, a[i], b[j], autojunk=False).ratio() > SIM):
                out.append((i, j))
    return out


def main():
    M = ROOT / "metamorphic_data"
    orig = pd.read_parquet(M / "original.parquet")
    old = pd.read_parquet(ROOT / "metamorphic_data_1199" / "original.parquet").index
    meta = (load_dataset("arag0rn/SecVulEval", split="train").to_pandas().set_index("idx")
            .loc[orig.index, ["project", "commit_id", "cve_list", "func_name", "cwe_list"]])
    changed = pd.concat({m: pd.read_parquet(M / f"{m}.parquet").changed for m in REWRITES}, axis=1)
    pool = (~orig.index.isin(old) & meta.cwe_list.map(lambda c: bool(set(c) & LOCAL))
            & (orig.func_body.str.count("\n") <= SHORT) & (changed.sum(1) >= MIN_CHANGED))
    print(f"pool: {pool.sum()} functions ({orig.is_vulnerable[pool].sum()} vulnerable)")

    # leakage groups over pool + 1,199 together (commit, CVE, function name), as in make_split.py
    both = orig.index[pool].union(old)
    keys = {}
    edges = []
    for i, r in meta.loc[both].iterrows():
        for k in [("commit", r.commit_id), ("func", r.project, r.func_name), *(("cve", c) for c in r.cve_list)]:
            if k in keys:
                edges.append((i, keys[k]))
            else:
                keys[k] = i
    lines = {i: lines_of(orig.at[i, "func_body"]) for i in both}
    fresh = {i: lines[i] for i in orig.index[pool]}
    edges += near_pairs(fresh, {j: lines[j] for j in old}, same=False)
    edges += near_pairs(fresh, fresh, same=True)
    comp = components(list(both), edges)
    tainted = set(comp[old])
    keep = [i for i in orig.index[pool] if comp[i] not in tainted]
    print(f"after removing anything linked to the 1,199: {len(keep)}")

    rng = np.random.default_rng(SEED)
    one = [int(rng.choice(g.index)) for _, g in comp[keep].groupby(comp[keep])]    # one per cluster / group
    y = orig.is_vulnerable[one]
    pick = sorted(int(i) for lab in (True, False)
                  for i in rng.permutation(y.index[y == lab])[:N_PER_CLASS])
    print(f"one per cluster/group: {len(one)} ({y.sum()} vulnerable); sample: {len(pick)} "
          f"({orig.is_vulnerable[pick].sum()} vulnerable)")

    OUT.mkdir(exist_ok=True)
    base = orig.loc[pick]
    base.assign(changed=False).to_parquet(OUT / "original.parquet")
    table = pd.DataFrame({"is_vulnerable": base.is_vulnerable, "group": comp[pick].to_numpy(),
                          "project": meta.project[pick], "cwe": meta.cwe_list[pick].map(",".join)},
                         index=pd.Index(pick, name="idx"))
    for v in VERSIONS[1:]:
        if v in INSERTIONS:
            body = pd.Series({i: refactor_code(base.at[i, "func_body"], [INSERTIONS[v]], seed=i) for i in pick})
            d = pd.DataFrame({"func_body": body, "is_vulnerable": base.is_vulnerable, "changed": body != base.func_body})
        else:
            d = pd.read_parquet(M / f"{v}.parquet").loc[pick]
        assert (d.is_vulnerable == base.is_vulnerable).all()
        d.to_parquet(OUT / f"{v}.parquet")
        table[v] = d.changed.to_numpy()
    table.to_csv(TABLE)
    print("changed share per MR:", table[VERSIONS[1:]].mean().round(2).to_dict())
    print(f"wrote {OUT}/ and {TABLE}")


if __name__ == "__main__":
    main()
