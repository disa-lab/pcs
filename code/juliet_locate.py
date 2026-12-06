"""Bug localization data (Sec. 5.6) and line alignment (Sec. 4.4).

    python code/juliet_locate.py build      ->  data/juliet_locate_cwe/cases.parquet
        (needs Juliet C/C++ 1.3 from NIST SARD test suite 112 unpacked under data/raw/juliet/official/C; the
         prepared cases.parquet is already included, so this step is only needed to rebuild it)

Cases: single-file Juliet C 1.3 test cases with exactly one function named *bad* that holds the FLAW /
POTENTIAL FLAW comments itself. Input: that function, comments and blank lines removed, giveaway identifiers renamed
to helper_N, at most 60 lines, presented with line numbers. Ground truth: the code line right after each FLAW /
POTENTIAL FLAW comment. Split by CWE (related CWEs grouped): calibration, test (at most 500 cases per CWE) and a
fine-tuning part that the paper does not use. Each case carries its 8 program variants (refactor_c.py, M4-M11).

line_map maps every line of a variant to its line in the original function by token similarity (MIN_SIM), so that an
answer on a variant can be compared with the answer on the original.
"""
import argparse
import difflib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from common import GIVEAWAY, JULIET, KEYWORDS, MR_OPS, TOKEN, functions, strip_comments
from config import DATA
from refactor_c import refactor_code




WORK = DATA / "juliet_locate_cwe"


N_CAL, N_TEST, PER_FAMILY, MAX_LINES, MIN_SIM, SEED = 2000, 500, 2, 60, 0.6, 0


CWE_GROUPS = {"buffer": [121, 122, 124, 126, 127, 680], "integer": [190, 191, 194, 195, 196, 197, 681],
              "memory": [401, 415, 416, 590, 761, 762, 763], "null": [476, 690]}


CWE_FIXED = {"buffer": "train", "integer": "test", "memory": "test", "null": "cal"}   # the big groups, spread out


CWE_SHARES, TEST_CAP = {"cal": 0.15, "test": 0.25}, 500


CAL_SHARE = 0.3                 # --full: share of each CWE's cases (whole families) for calibration


FLAW_COMMENT = re.compile(r"/\*\s*(?:POTENTIAL\s+)?FLAW.*?\*/", re.S)


SYSTEM = "You are a security expert who finds vulnerabilities in C/C++ code."


PROMPT = """The following C function contains a security vulnerability. Its lines are numbered. Which single line \
contains the vulnerability? Answer with only the line number, in the form <line>N</line>.

```c
{code}
```"""


# ---------------------------------------------------------------- cases
def lines_of(code: str) -> list[str]:
    return [l.rstrip() for l in code.splitlines() if l.strip()]


def numbered(code: str) -> str:
    return "\n".join(f"{n}| {l}" for n, l in enumerate(lines_of(code), 1))


def case_of(path: str):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    src = text.encode("utf-8", "replace")
    bad = [f for f in functions(text) if "bad" in f[0].lower()]
    if len(bad) != 1:
        return None
    raw = src[bad[0][1]:bad[0][2]].decode("utf-8", "replace")
    marked = strip_comments(FLAW_COMMENT.sub(" FLAWMARK ", raw))
    flaw_raw, after = [], False
    for l in marked.splitlines():                         # the first code line after each FLAW comment
        after = after or "FLAWMARK" in l
        code = l.replace("FLAWMARK", "").strip()
        if after and code:
            flaw_raw.append(code)
            after = False
    if not flaw_raw:
        return None
    names = {}
    rename = lambda s: GIVEAWAY.sub(lambda m: names.setdefault(m.group(0), f"helper_{len(names)}"), s)
    inp = "\n".join(lines_of(rename(strip_comments(raw))))
    ls = [l.strip() for l in inp.splitlines()]
    if len(ls) > MAX_LINES:
        return None
    flaws = []
    for f in flaw_raw:
        hit = [i for i, l in enumerate(ls) if l == rename(f)]
        if len(hit) != 1:                                  # ambiguous or lost: drop the case
            return None
        flaws.append(hit[0])
    name = Path(path).name
    return {"path": path, "family": re.sub(r"_\d+[a-z]?\.c$", "", name), "cwe": name.split("_")[0], "input": inp,
            "flaws": json.dumps(sorted(set(flaws))), "n_lines": len(ls)}


def build(families_from: str | None = None, full: bool = False, cwe: bool = False):
    rng = np.random.default_rng(SEED)
    paths = sorted(str(p) for p in (JULIET / "testcases").glob("CWE*/**/*.c") if re.search(r"_\d+\.c$", p.name))
    with ProcessPoolExecutor(32) as ex:
        d = pd.DataFrame([c for c in ex.map(case_of, paths, chunksize=32) if c])
    print(f"single-file C cases: {len(paths)}; usable (one bad function holding its FLAW lines): {len(d)}, "
          f"{d.family.nunique()} families, {d.cwe.nunique()} CWEs", flush=True)
    if families_from:                                      # same families and split, more cases per family
        split = pd.read_parquet(families_from).groupby("family").split.first().to_dict()
        d = d[d.family.isin(split)].sample(frac=1, random_state=SEED)
        d["split"] = d.family.map(split)
        d = d.assign(rank=d.groupby("family").cumcount()).sort_values("rank", kind="stable")
        d = pd.concat([d[d.split == "cal"].head(N_CAL), d[d.split == "test"].head(N_TEST)]).drop(columns="rank")
        d = d.reset_index(drop=True)
    elif cwe:
        d = _cwe_split(d, rng)
    elif full:
        d = _full_split(d, rng)
    else:
        d = _fresh_split(d, rng)
    d["mrs"] = [json.dumps({v: "\n".join(lines_of(refactor_code(r.input, ops, lang="c",
                                                               seed=(i if v in ("dead_code_insertion", "comment_insertion") else 0))))
                            for v, ops in MR_OPS.items()}) for i, r in d.iterrows()]
    WORK.mkdir(exist_ok=True)
    d.to_parquet(WORK / "cases.parquet")
    print(d.groupby("split").agg(cases=("path", "size"), families=("family", "nunique"), cwes=("cwe", "nunique"),
                                 lines=("n_lines", "mean")).to_string())
    for v in MR_OPS:
        print(f"  {v}: changed {100 * np.mean([json.loads(m)[v] != x for m, x in zip(d.mrs, d.input)]):.0f}%")


def _cwe_split(d: pd.DataFrame, rng) -> pd.DataFrame:
    """Each CWE in one part only (related CWEs grouped). The big groups go where CWE_FIXED says, so every part has a
    different kind of memory / integer bug; the other CWEs are shuffled into calibration and test until those reach
    their CWE_SHARES of all cases, the rest to fine-tuning. Test keeps at most TEST_CAP cases per CWE (whole families
    at random). Fine-tuning cases -> WORK/train.parquet; calibration and test returned."""
    g = {f"CWE{c}": k for k, cs in CWE_GROUPS.items() for c in cs}
    d = d.assign(group=d.cwe.map(lambda c: g.get(c, c)))
    part = dict(CWE_FIXED)
    per = d.cwe.value_counts()
    size = lambda k, p: sum(min(per[c], TEST_CAP) if p == "test" else per[c] for c in d.cwe[d.group == k].unique())
    n = {"cal": 0, "test": 0}
    for k, v in part.items():
        if v in n:
            n[v] += size(k, v)
    for k in rng.permutation(sorted(set(d.group) - set(part))):
        open_ = [p for p in ("test", "cal") if n[p] + size(k, p) <= CWE_SHARES[p] * len(d)]
        part[k] = open_[0] if open_ else "train"
        if open_:
            n[open_[0]] += size(k, open_[0])
    d["split"] = d.group.map(part)
    keep = []
    for _, c in d[d.split == "test"].groupby("cwe"):
        fams = rng.permutation(c.family.unique())
        cum = c.family.value_counts()[fams].cumsum().to_numpy()
        keep += list(c.index[c.family.isin(set(fams[cum <= TEST_CAP]) or {fams[0]})])
    WORK.mkdir(exist_ok=True)
    d[d.split == "train"].sample(frac=1, random_state=SEED).reset_index(drop=True).to_parquet(WORK / "train.parquet")
    out = pd.concat([d[d.split == "cal"], d.loc[keep]])
    for s, x in (("train", d[d.split == "train"]), ("cal", out[out.split == "cal"]), ("test", out[out.split == "test"])):
        print(f"{s}: {len(x)} cases, {x.cwe.nunique()} CWEs, {x.family.nunique()} families; groups: "
              + ", ".join(f"{k} {v}" for k, v in x.group.value_counts().head(6).items()), flush=True)
    return out.drop(columns="group").reset_index(drop=True)


def _full_split(d: pd.DataFrame, rng) -> pd.DataFrame:
    """Every usable case; within each CWE, whole families (~CAL_SHARE of its cases) to calibration, the rest to test."""
    cal = set()
    for _, g in d.groupby("cwe"):
        fams = rng.permutation(g.family.unique())
        cum = g.family.value_counts()[fams].cumsum().to_numpy()
        cal |= set(fams[cum <= CAL_SHARE * len(g)]) or ({fams[0]} if len(fams) > 1 else set())
    return d.assign(split=np.where(d.family.isin(cal), "cal", "test")).reset_index(drop=True)


def _fresh_split(d: pd.DataFrame, rng) -> pd.DataFrame:
    d = d.sample(frac=1, random_state=SEED).groupby("family").head(PER_FAMILY)
    fams = np.array(d.family.unique(), dtype=object)
    rng.shuffle(fams)
    split, n = {}, {"test": 0, "cal": 0}
    for f in fams:
        part = "test" if n["test"] < N_TEST else "cal" if n["cal"] < N_CAL else None
        if part is None:
            break
        split[f] = part
        n[part] += (d.family == f).sum()
    d = d[d.family.isin(split)].copy()
    d["split"] = d.family.map(split)
    return d.reset_index(drop=True)


# ---------------------------------------------------------------- line mapping
def line_map(orig: list[str], new: list[str]) -> list[int | None]:
    """For each line of a version, the most similar original line (None: no code token, or similarity < MIN_SIM)."""
    ident = lambda ts: [t if (t in KEYWORDS or not re.match(r"[A-Za-z_]", t)) else "ID" for t in ts]
    ot = [TOKEN.findall(l) for l in orig]
    oi = [ident(t) for t in ot]
    out = []
    for j, l in enumerate(new):
        nt = TOKEN.findall(l)
        if not any(re.match(r"\w", t) for t in nt):
            out.append(None)
            continue
        ni = ident(nt)
        sims = [0.5 * difflib.SequenceMatcher(None, a, nt, autojunk=False).ratio()
                + 0.5 * difflib.SequenceMatcher(None, b, ni, autojunk=False).ratio()
                - 0.1 * abs(i / len(orig) - j / len(new)) for i, (a, b) in enumerate(zip(ot, oi))]
        i = int(np.argmax(sims))
        out.append(i if sims[i] >= MIN_SIM else None)
    # punctuation-only lines (`;`, braces): an identical original line between the neighbouring mapped lines, the one
    # whose offset from the previous mapped line matches best (CWE401/457 flaw lines are often a bare `;`)
    code = [(j, i) for j, i in enumerate(out) if i is not None]
    pj, op = -1, -1
    for j, l in enumerate(new):
        if out[j] is None and l.strip():
            oq = min((b for a, b in code if a > j), default=len(orig))
            cand = [i for i in range(op + 1, oq) if orig[i].strip() == l.strip()]
            if cand:
                out[j] = min(cand, key=lambda i: abs((i - op) - (j - pj)))
        if out[j] is not None:
            pj, op = j, out[j]
    return out


# ---------------------------------------------------------------- evaluation
def answer_line(raw: str) -> int | None:
    m = re.search(r"<line>\s*(\d+)", raw) or re.search(r"\d+", raw)
    return int(m.group(1) if m.re.groups else m.group(0)) if m else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build"])
    ap.parse_args()
    build(cwe=True)                                  # the CWE split used in the paper
