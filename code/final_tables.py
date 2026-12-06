"""Final RQ1-RQ4 tables for the three studies, one model set (Claude Haiku 5.5, DeepSeek V4.1 Flash, Qwen3.8 Flash),
one baseline set (matched self-consistency, SPUQ, BSDetector, SelfCheckGPT, 1S top-2, 2S top-2).

    python code/final_tables.py   ->  results/final_rq1-4.md  (Tables 5-9)

Text: 933 items, repeated stratified 5-fold x 10 (weights fitted on training folds, every item scored out of fold).
Code: weights fitted on the calibration split (unified_eval.py --source api export); vulnerability classification 308
test functions, bug localization 4,568 test cases (RQ2: the 2,000-case subsample that has the baseline calls).
Every method scores the same prediction y0 (the original prompt's first sample, T 1); unparseable y0 = wrong, conf 0.
  SC          share of the other samples of the original repeating y0 (text 3, code 8: the PCS query budget)
  SPUQ        share of 8 answers (3 paraphrased instructions, 2 system messages, 2 dummy insertions, greedy; 1 sample)
              equal to y0
  BSDetector  0.7 x observed consistency (= SC: exact match on a label / line) + 0.3 x self-reflection (mean of two
              follow-up questions, A correct 1 / B incorrect 0 / C not sure 0.5; unparsed 0.5)
  SelfCheckGPT unigram (avg) on the raw responses (main = y0's response, samples = the SC samples)
  1S / 2S     stated probability of y0 (normalised over the two guesses); unusable reply 0.5
Recalibration (RQ1): Platt (slope >= 0) and isotonic, out of fold (code: cross-fitted on the test items, 5 x 10).
95% CIs: 2,000 paired resamples of items (text) / leakage groups (classification) / families (localization).
"""
import json
import pickle
import re
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

import api_run as A
import ct2_baselines as CB
import juliet_locate as J
import nct2_loc as NL
import text_baselines as TB
import text_study as T
from ct_freetext_gen import parse as parse_label
from evaluate import auroc, fit_joint, fit_single
from nocall_baselines import recal, selfcheck_unigram
from text_cv import FOLDS, REPEATS, agree, class_rows
from unified_eval import API_DIR, MR_COLS, boot_sets, brier, diff_ci, ece
from config import RESULTS

M = ["haiku", "deepseek", "qwen38"]
NAME = {"haiku": "Claude Haiku 5.5", "deepseek": "DeepSeek V4.1 Flash", "qwen38": "Qwen3.8 Flash"}
SHORT = {"haiku": "H", "deepseek": "DS", "qwen38": "Q3"}
BASE = A.OUT / "baselines"
SEED = 20261122
f = lambda x: f"{x:.3f}"
METHODS = ["Self-consistency", "SPUQ", "BSDetector", "SelfCheckGPT", "1S top-2", "2S top-2"]


def bsd_score(raw):
    m = re.findall(r"answer\s*[:：]\s*\(?\s*([ABC])\b", raw or "", re.I)
    return {"A": 1.0, "B": 0.0, "C": 0.5}[m[-1].upper()] if m else 0.5


class Study:
    """Per model: ok, pcs, F (versions), drop (V-1, n), w, sc, base{method: conf}, groups, sub (RQ2 mask), splits."""


# ------------------------------------------------------------------------------------------------ text
def text_study():
    out = []
    for ds, (dname, size, _) in T.DATASETS.items():
        d = T.load(ds)
        labels, y = list(size), d.label.to_numpy()
        splits = list(RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=T.SEED).split(y, y))
        per, Ls, SMP = {}, {}, {}
        for m in M:
            R = {(r["ds"], r["idx"], r["v"], r["k"]): r["raw"] for r in map(json.loads, open(T.W / f"labels_{m}.jsonl")) if r["ds"] == ds}
            P = {k: T.parse(v, labels) for k, v in R.items()}
            Lab = np.array([[P.get((ds, int(i), v, 0)) for v in T.VERS] for i in d.idx], dtype=object)
            Ls[m] = Lab
            y0 = Lab[:, 0]
            smp = [[P.get((ds, int(i), "original", k)) for k in range(1 + T.N_SC)] for i in d.idx]
            SMP[m] = smp
            raws = [[R.get((ds, int(i), "original", k), "") for k in range(1 + T.N_SC)] for i in d.idx]
            F, ok = agree(Lab, y0), (y0 == y).astype(float)
            V = F.shape[1]
            pcs, drop, W = np.zeros(len(d)), np.zeros((V, len(d))), []
            for tr, te in splits:
                X, t = class_rows(Lab, y, labels, tr)
                w = fit_single(X, t)
                W.append(w)
                pcs[te] += F[te] @ w / REPEATS
                for k in range(1, V):
                    keep = [j for j in range(V) if j != k]
                    drop[k, te] += F[te][:, keep] @ fit_single(X[:, keep], t) / REPEATS
            valid = y0 != None
            sc = np.array([np.mean([s[k] == s[0] for k in range(1, len(s))]) if valid[n] else 0 for n, s in enumerate(smp)])
            B = {(r["idx"], r["m"]): r["raw"] for r in map(json.loads, open(T.W / f"base_{m}.jsonl")) if r["ds"] == ds}
            g = lambda i, k: B.get((int(i), k))

            def vc(raw, n):
                if not valid[n]:
                    return 0.0
                c = TB.verbal_conf(TB.parse_verbal(raw or "", labels), y0[n])
                return 0.5 if c is None else c
            spq = np.array([np.mean([T.parse(g(i, f"spuq_{v}") or "", labels) == y0[n] for v in TB.SPUQ_VARIANTS + ["temp"]])
                            if valid[n] else 0 for n, i in enumerate(d.idx)])
            refl = np.array([np.mean([bsd_score(g(i, b)) for b in ("bsd1", "bsd2")]) for i in d.idx])
            scg = np.array([selfcheck_unigram(r)[0] for r in raws])
            base = {"Self-consistency": sc, "SPUQ": spq, "BSDetector": np.where(valid, 0.7 * sc + 0.3 * refl, 0),
                    "SelfCheckGPT": np.where(valid, scg, scg.min() - 1),
                    "1S top-2": np.array([vc(g(i, "1S"), n) for n, i in enumerate(d.idx)]),
                    "2S top-2": np.array([vc((g(i, "2S_a") or "") + "\n" + (g(i, "2S_b") or ""), n) for n, i in enumerate(d.idx)])}
            per[m] = dict(ok=ok, pcs=pcs, F=F, drop=drop, w=np.mean(W, 0), base=base, sub=np.ones(len(d), bool))
        multi = []
        for c in [c for n in (2, 3) for c in combinations(M, n)]:
            O = np.stack([Ls[m][:, 0] for m in c], 1)
            comb = np.empty(len(O), dtype=object)
            for n in range(len(O)):
                v = [x for x in O[n] if x is not None]
                if v:
                    top = max(v.count(x) for x in v)
                    comb[n] = next(x for x in O[n] if x is not None and v.count(x) == top)
            ok = (comb == y).astype(float)
            mv = np.array([np.mean([x == comb[n] for x in O[n]]) if comb[n] is not None else 0 for n in range(len(O))])
            pool = np.array([np.mean([x == comb[n] for m in c for x in SMP[m][n]]) if comb[n] is not None else 0 for n in range(len(O))])
            Xa = np.stack([agree(Ls[m], comb) for m in c], 1)
            p = np.zeros(len(d))
            for tr, te in splits:
                Xc = np.stack([class_rows(Ls[m], y, labels, tr)[0] for m in c], 1)
                w, a = fit_joint(Xc, class_rows(Ls[c[0]], y, labels, tr)[1])
                p[te] += np.einsum("nlm,l,m->n", Xa[te], a, w) / REPEATS
            multi.append((c, ok, mv, pool, p, 4 * len(c)))
        out.append(dict(title=dname, per=per, multi=multi, boot=boot_sets(np.arange(len(d))), splits=splits,
                        mrs=["MR1", "MR2", "MR3"]))
    return out


# ------------------------------------------------------------------------------------------------ code
def code_study(task):
    E = pickle.load(open(API_DIR.parent / f"export_{task}_api.pkl", "rb"))
    per, ref = {}, E[("single", M[0])]
    if task == "loc":
        cases = pd.read_parquet(J.WORK / "cases.parquet")
        sub_ids = set(sorted(np.random.default_rng(0).choice(np.flatnonzero(cases.split == "test"), 2000, replace=False).tolist()))
    for m in M:
        e = E[("single", m)]
        ok, pcs, F, Xc, tc = e["yt"], e["pcs"], e["F"], e["Xc"], e["tc"]
        V = F.shape[1]
        drop = np.zeros((V, len(ok)))
        for k in range(1, V):
            keep = [j for j in range(V) if j != k]
            drop[k] = F[:, keep] @ fit_single(Xc[:, keep], tc)
        smp = [list(s) + [-1] * (9 - len(s)) for s in e["samples"]]
        y0 = np.array([s[0] for s in smp])
        valid = y0 >= 0
        sc = np.array([np.mean([s[k] == s[0] for k in range(1, 9)]) if valid[n] else 0 for n, s in enumerate(smp)])
        scg = np.array([selfcheck_unigram(r)[0] for r in e["raw"]])
        B = {}
        p = BASE / f"{task}_{m}.jsonl"
        for r in map(json.loads, open(p)):
            B[(r["idx"], r["m"])] = r["raw"]
        ids = e["ids"]
        if task == "cls":
            ans = lambda raw, n: (lambda x: -1 if x is None else x)(parse_label(raw or ""))
            sub = np.ones(len(ok), bool)

            def verbal(raw, n):
                if not valid[n]:
                    return 0.0
                pv = CB.score(CB.parse(raw or ""))
                return 0.5 if pv is None else (pv if y0[n] == 1 else 1 - pv)
        else:
            nl = e["n_lines"]
            ans = lambda raw, n: (lambda a: a - 1 if a is not None and 1 <= a <= nl[n] else -1)(A.answer_line(raw or ""))
            sub = np.array([int(i) in sub_ids for i in ids])

            def verbal(raw, n):
                if not valid[n]:
                    return 0.0
                s = NL.score(NL.parse(raw or ""), int(y0[n]) + 1)
                return 0.5 if s is None else s
        # RQ2 items: in the baseline sample and (valid y0) both BSDetector replies present (the run stopped when the
        # OpenRouter credit ran out during Qwen's localization BSDetector step)
        has = np.array([(not valid[n]) or ((int(i), "bsd1") in B and (int(i), "bsd2") in B) for n, i in enumerate(ids)])
        sub &= has
        nan = np.full(len(ok), np.nan)
        spq, refl, v1, v2 = nan.copy(), nan.copy(), nan.copy(), nan.copy()
        for n, i in enumerate(ids):
            i = int(i)
            if not sub[n]:
                continue
            spq[n] = np.mean([ans(B.get((i, f"spuq_{v}")), n) == y0[n] for v in TB.SPUQ_VARIANTS + ["temp"]]) if valid[n] else 0
            refl[n] = np.mean([bsd_score(B.get((i, b))) for b in ("bsd1", "bsd2")])
            v1[n] = verbal(B.get((i, "1S")), n)
            v2[n] = verbal((B.get((i, "2S_a")) or "") + "\n" + (B.get((i, "2S_b")) or ""), n)
        base = {"Self-consistency": sc, "SPUQ": spq, "BSDetector": np.where(valid, 0.7 * sc + 0.3 * refl, 0),
                "SelfCheckGPT": np.where(valid, scg, scg.min() - 1), "1S top-2": v1, "2S top-2": v2}
        per[m] = dict(ok=ok, pcs=pcs, F=F, drop=drop, w=e["w"], base=base, sub=sub)
    multi = []
    for c in [c for n in (2, 3) for c in combinations(M, n)]:
        e = E[("multi", c)]
        pool = np.array([np.mean([x == e["comb"][n] for m in c for x in E[("single", m)]["samples"][n]]) if e["comb"][n] >= 0 else 0
                         for n in range(len(e["yt"]))])
        multi.append((c, e["yt"], e["mv"], pool, e["pcs"], 9 * len(c)))
    ok0 = ref["yt"]
    splits = list(RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED).split(ok0, ok0))
    return [dict(title=None, per=per, multi=multi, boot=boot_sets(ref["groups"]), splits=None, mrs=list(MR_COLS.values()),
                 groups=ref["groups"])]


# ------------------------------------------------------------------------------------------------ tables
def tables(blocks, label):
    t1, t2, t3, t4a, t4b, t4c = [], [], [], [], [], []
    ari = {k: [] for k in METHODS + ["MV", "pooled SC"]}
    for b in blocks:
        pre = f"{b['title']} | " if b["title"] else ""
        for m in M:
            r = b["per"][m]
            ok, pcs, sc = r["ok"], r["pcs"], r["base"]["Self-consistency"]
            boot = b["boot"]
            dci = lambda yy, x, z, bt=boot: diff_ci(yy, x, z, [s for s in bt if 0 < yy[s].sum() < len(s)])
            splits = b["splits"] or list(RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED).split(ok, ok))
            pl_sc, iso_sc = recal(splits, sc, ok)
            pl_pcs, _ = recal(splits, pcs, ok)
            ec = lambda p, yy=ok: f"{f(ece(p, yy))} / {f(brier(p, yy))}"
            ari["Self-consistency"].append(auroc(ok, pcs) / auroc(ok, sc) - 1)
            t1.append(f"| {pre}{NAME[m]} | {len(ok)} | {ok.mean():.3f} | {f(auroc(ok, sc))} | **{f(auroc(ok, pcs))}** | {dci(ok, pcs, sc)} | "
                      f"{ec(pcs)} | {ec(sc)} | {ec(pl_pcs)} | {ec(pl_sc)} | {ec(iso_sc)} |")
            # RQ2 on the items that have every baseline
            s = r["sub"]
            ys, ps = ok[s], pcs[s]
            if s.all():
                bsub = boot
            else:
                bsub = boot_sets(b["groups"][s])
            dsub = lambda x, z: diff_ci(ys, x, z, [q for q in bsub if 0 < ys[q].sum() < len(q)])
            t2.append(f"| {pre}{NAME[m]} | PCS | {s.sum()} | **{f(auroc(ys, ps))}** | – | {f(ece(ps, ys))} / {f(brier(ps, ys))} |")
            for k in METHODS:
                q = r["base"][k][s]
                if k != "Self-consistency":
                    ari[k].append(auroc(ys, ps) / auroc(ys, q) - 1)
                cal = f"{f(ece(q, ys))} / {f(brier(q, ys))}" if k != "SelfCheckGPT" else "– (not a probability)"
                t2.append(f"| | {k} | | {f(auroc(ys, q))} | {dsub(ps, q)} | {cal} |")
            # RQ4
            F, V = r["F"], r["F"].shape[1]
            t4a.append(f"| {pre}{NAME[m]} | " + " | ".join(f(auroc(ok, F[:, k])) for k in range(1, V)) +
                       f" | {f(auroc(ok, F.mean(1)))} | **{f(auroc(ok, pcs))}** |")
            t4b.append(f"| {pre}{NAME[m]} | **{f(auroc(ok, pcs))}** | " +
                       " | ".join(f"{f(auroc(ok, r['drop'][k]))} ({auroc(ok, r['drop'][k]) - auroc(ok, pcs):+.3f})" for k in range(1, V)) + " |")
            t4c.append(f"| {pre}{NAME[m]} | " + " | ".join(f"{x:.2f}" for x in r["w"]) + " |")
        for c, ok, mv, pool, p, nq in b["multi"]:
            dci = lambda yy, x, z: diff_ci(yy, x, z, [s for s in b["boot"] if 0 < yy[s].sum() < len(s)])
            ari["MV"].append(auroc(ok, p) / auroc(ok, mv) - 1)
            ari["pooled SC"].append(auroc(ok, p) / auroc(ok, pool) - 1)
            t3.append(f"| {pre}{' + '.join(SHORT[m] for m in c)} | {nq} | {ok.mean():.3f} | {f(auroc(ok, mv))} | {f(auroc(ok, pool))} | "
                      f"**{f(auroc(ok, p))}** | {dci(ok, p, mv)} | {dci(ok, p, pool)} | {f(ece(p, ok))} / {f(ece(pool, ok))} |")
    A_ = lambda k: f"{np.mean(ari[k]):+.1%}"
    dsh, dsl = ("Dataset | ", "---|") if blocks[0]["title"] else ("", "")
    mrs = blocks[0]["mrs"]
    n2 = "items" if blocks[0]["title"] else ("test cases (subsample)" if "localization" in label else "items")
    out = [f"## {label}", "",
           f"### RQ1: PCS vs matched self-consistency", "",
           f"| {dsh}LLM | n | Acc. | SC | PCS | PCS − SC (95% CI) | PCS ECE / Brier | SC ECE / Brier | PCS + Platt | SC + Platt | SC + isotonic |",
           f"|{dsl}---|---|---|---|---|---|---|---|---|---|---|", *t1, "",
           f"**Average relative AUROC improvement of PCS over SC: {A_('Self-consistency')}.** Platt / isotonic: ECE / Brier.", "",
           "### RQ2: PCS vs black-box confidence methods", "",
           f"| {dsh}LLM | Method | n | AUROC | PCS − method (95% CI) | ECE / Brier |", f"|{dsl}---|---|---|---|---|---|", *t2, "",
           "Average relative AUROC improvement of PCS: " + "; ".join(f"vs {k} {A_(k)}" for k in METHODS) + ".", "",
           "### RQ3: several models", "",
           "Combined prediction = majority of the models' sampled original answers. MV = share of models agreeing with it; pooled SC = "
           "share of all samples of the original (every model; same number of queries as PCS) agreeing with it.", "",
           f"| {dsh}LLMs | Queries | Acc. | MV | Pooled SC | PCS | PCS − MV (95% CI) | PCS − pooled SC (95% CI) | ECE PCS / pooled SC |",
           f"|{dsl}---|---|---|---|---|---|---|---|---|", *t3, "",
           f"**Average relative AUROC improvement of PCS: vs MV {A_('MV')}; vs pooled SC {A_('pooled SC')}.**", "",
           "### RQ4: contribution of each MR", "",
           "Each MR alone (AUROC of 'this version agrees with the prediction'), uniform weights, PCS:", "",
           f"| {dsh}LLM | " + " | ".join(mrs) + " | Uniform | PCS |", f"|{dsl}---|" + "---|" * (len(mrs) + 2), *t4a, "",
           "PCS refitted without one MR (change vs full PCS):", "",
           f"| {dsh}LLM | PCS (all) | " + " | ".join(f"without {x}" for x in mrs) + " |", f"|{dsl}---|---|" + "---|" * len(mrs), *t4b, "",
           "Fitted weights (original first):", "",
           f"| {dsh}LLM | Original | " + " | ".join(mrs) + " |", f"|{dsl}---|---|" + "---|" * len(mrs), *t4c, ""]
    return out


def main():
    out = ["# Final tables: RQ1-RQ4 for the three studies", "",
           "Models: Claude Haiku 5.5, DeepSeek V4.1 Flash, Qwen3.8 Flash (zero-shot, reasoning off, OpenRouter). "
           "Baselines: matched self-consistency, SPUQ, BSDetector, SelfCheckGPT (unigram), 1S / 2S top-2. "
           "AUROC for 'prediction right'; * = 95% CI excludes 0. Details of every method in final_tables.py.", ""]
    out += tables(text_study(), "Study 1: Text classification (Gossipcop 393, Politifact 135, Sentiment 405; 5-fold x 10)")
    out += tables(code_study("cls"), "Study 2: Vulnerability classification (308 test functions)")
    out += tables(code_study("loc"), "Study 3: Bug localization (4,568 test cases; RQ2 on a 2,000-case subsample)")
    p = RESULTS / "final_rq1-4.md"
    p.write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
