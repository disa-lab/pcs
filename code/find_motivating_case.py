"""Find a real bug-localization case for the paper's motivating example (Section 2), from the zero-shot API results.
No new API calls.

    python code/find_motivating_case.py [--model haiku] [--max-lines 18] [--max-pcs 0.6]
      ->  results/motivating_cases_<model>.json   (top 15)

Same data and logic as `unified_eval.py --task loc` (loc()): cases data/juliet_locate_cwe/cases.parquet,
flaw lines d.flaws (0-based); answers api_runs/unified/<model>.jsonl ("smp|split|idx|version|k"), parsed with
api_run.answer_line and mapped to original lines with common.line_maps (same mapped() helper).
PCS: sample 0 of each of the 9 versions (R = 1); learned confidence = F @ w with w = fit_single on the calibration rows
(unified_rows); equal-weight confidence = share of the 9 versions agreeing with the original answer.
Matched self-consistency: share of samples 1-8 of the original prompt that repeat sample 0 (test split).
Kept test cases: original answer parseable and wrong; SC = 1.0; learned PCS <= max-pcs; at least one transformed
version points to a flaw line; at most max-lines lines. Sorted by PCS (lowest first), then more versions on the flaw,
then fewer lines. If fewer than 3 candidates, retried with 25 lines and PCS <= 0.7.
"""
import argparse
import json

import numpy as np
import pandas as pd

import juliet_locate as J
from api_run import answer_line
from evaluate import VERSIONS, fit_single
from common import line_maps
from config import RESULTS
from unified_eval import API_DIR, unified_rows

V = len(VERSIONS)


def load(model):
    d = pd.read_parquet(J.WORK / "cases.parquet")
    flaws = [set(json.loads(x)) for x in d.flaws]
    maps = line_maps(d)
    pos = {v: k for k, v in enumerate(VERSIONS)}

    def mapped(i, v, a):                                     # as in unified_eval.loc()
        if a is None:
            return -1
        mp = maps[i].get(v) if v != "original" else None
        n = d.n_lines[i] if mp is None else len(mp)
        if not 1 <= a <= n:
            return -1
        x = a - 1 if mp is None else mp[a - 1]
        return -1 if x is None else x

    S = [[[] for _ in range(V)] for _ in range(len(d))]
    raw0 = {}
    for r in map(json.loads, open(API_DIR / f"{model}.jsonl")):
        if r["id"].startswith("smp|"):
            _, _, i, v, k = r["id"].split("|")
            i, k = int(i), int(k)
            S[i][pos[v]].append((k, mapped(i, v, answer_line(r["raw"]))))
            if v == "original" and k == 0:
                raw0[i] = r["raw"]
    S = [[[x for _, x in sorted(c)] for c in row] for row in S]
    A = np.array([[s[0] if s else -1 for s in row] for row in S])
    y0 = A[:, 0]
    cal, te = (d.split == "cal").to_numpy(), (d.split == "test").to_numpy()
    Xc, tc = [], []
    for i in np.flatnonzero(cal):
        x, t = unified_rows(A[i], range(d.n_lines[i]), flaws[i])
        Xc.append(x), tc.append(t)
    w = fit_single(np.vstack(Xc), np.concatenate(tc))
    F = ((A == y0[:, None]) & (y0[:, None] >= 0)).astype(float)
    pcs, eq = F @ w, F.mean(1)
    sc = np.full(len(d), np.nan)
    for i in np.flatnonzero(te):
        s = S[i][0]
        sc[i] = np.mean([x == y0[i] for x in s[1:]]) if y0[i] >= 0 else 0
    return d, flaws, maps, A, y0, pcs, eq, sc, w, raw0, te


def candidates(d, flaws, A, y0, pcs, sc, te, max_lines, max_pcs):
    out = []
    for i in np.flatnonzero(te):
        if y0[i] < 0 or y0[i] in flaws[i] or sc[i] != 1.0 or pcs[i] > max_pcs or d.n_lines[i] > max_lines:
            continue
        on_flaw = sum(A[i, k] >= 0 and A[i, k] in flaws[i] for k in range(1, V))
        if on_flaw >= 1:
            out.append((pcs[i], -on_flaw, d.n_lines[i], i, on_flaw))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--max-lines", type=int, default=18)
    ap.add_argument("--max-pcs", type=float, default=0.6)
    a = ap.parse_args()
    d, flaws, maps, A, y0, pcs, eq, sc, w, raw0, te = load(a.model)
    thr = (a.max_lines, a.max_pcs)
    cand = candidates(d, flaws, A, y0, pcs, sc, te, *thr)
    if len(cand) < 3:
        thr = (25, 0.7)
        cand = candidates(d, flaws, A, y0, pcs, sc, te, *thr)
    print(f"{a.model}: {len(cand)} candidates with n_lines <= {thr[0]} and PCS <= {thr[1]}")
    print("learned weights: " + ", ".join(f"{v} {x:.3f}" for v, x in zip(VERSIONS, w)))
    rows = []
    for p, _, n, i, on_flaw in cand[:15]:
        i = int(i)
        r = d.iloc[i]
        mrs = json.loads(r.mrs)
        ans = {v: (None if A[i, k] < 0 else int(A[i, k]) + 1) for k, v in enumerate(VERSIONS)}
        rows.append({
            "idx": i, "path": r.path, "family": r.family, "cwe": r.cwe, "n_lines": int(r.n_lines),
            "flaw_lines": sorted(int(x) + 1 for x in flaws[i]), "original_answer": int(y0[i]) + 1,
            "self_consistency": float(sc[i]), "pcs_learned": round(float(pcs[i]), 4), "pcs_equal_weights": round(float(eq[i]), 4),
            "versions_on_flaw": int(on_flaw), "answers_mapped_to_original": ans,
            "identical_to_original": [v for v in VERSIONS[1:] if J.lines_of(mrs[v]) == J.lines_of(r.input)],
            "original_code_numbered": J.numbered(r.input),
            "transformed_code_numbered": {v: J.numbered(mrs[v]) for v in VERSIONS[1:]},
            "raw_answer_original": raw0.get(i)})
        print(f"  idx {i:5d} {r.cwe:7s} lines {int(r.n_lines):2d}  flaw {rows[-1]['flaw_lines']}  answer {int(y0[i]) + 1}  "
              f"SC {sc[i]:.2f}  PCS {pcs[i]:.3f}  equal {eq[i]:.3f}  versions on flaw {on_flaw}  "
              f"identical {len(rows[-1]['identical_to_original'])}")
    out = {"model": a.model, "thresholds": {"max_lines": thr[0], "max_pcs_learned": thr[1]}, "n_candidates": len(cand),
           "learned_weights": {v: round(float(x), 4) for v, x in zip(VERSIONS, w)}, "cases": rows}
    p = RESULTS / f"motivating_cases_{a.model}.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"-> {p}")


if __name__ == "__main__":
    main()
