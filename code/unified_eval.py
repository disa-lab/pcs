"""PCS for the two code tasks (Algorithm 1, Eqs. 1-3) from the recorded API replies, and the exports used by final_tables.py.

    python code/unified_eval.py --task cls   ->  results/unified_ct_api.md,  data/api_runs/export_cls_api.pkl
    python code/unified_eval.py --task loc   ->  results/unified_nct_api.md, data/api_runs/export_loc_api.pkl

PCS = weighted vote. Each version k gives one answer at tau = 1 (R = 1), mapped to the original output space
(labels: identity; lines: line maps). s(c) = sum_k w_k 1[y_k = c]. Prediction = y_0 (the original version's sample);
confidence = s(y_0); unparseable y_0 = wrong, confidence 0. Weights: constrained least squares on calibration rows,
one per (item, candidate): classification 2 candidates, localization every line of the original function; target 1 if
the candidate is the true class / a flaw line. Primary metric: AUROC of the confidence vs 'y_0 is correct'; ECE (10
equal-width bins) and Brier. RQ1 baseline = matched self-consistency (9 samples of the original prompt, share of the
other 8 repeating sample 0). 95% CIs: paired bootstrap (classification: leakage groups; localization: families).
"""
import argparse
from collections import Counter
from itertools import combinations
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import juliet_locate as J
from evaluate import RESULTS, VERSIONS, auroc, fit_joint, fit_single, split_file
from config import DATA

MR_COLS = {v: f"MR{i}" for i, v in enumerate(VERSIONS[1:], 1)}

V = len(VERSIONS)
CORR = []
EXPORT = {}                                              # test-set arrays for nocall_baselines.py
f = lambda x: f"{x:.3f}"
SRC, SUFFIX = "api", "_api"                              # zero-shot OpenRouter runs (api_run.py --unified)
API_DIR = DATA / "api_runs" / "unified"
NAMES = {"haiku": "Claude Haiku 5.5", "deepseek": "DeepSeek V4.1 Flash", "qwen38": "Qwen3.8 Flash"}
SHORT = {"haiku": "H", "deepseek": "DS", "qwen38": "Q3"}
MODELS = list(NAMES)


def ece(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any())


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def boot_sets(groups, n=2000):
    ids = pd.factorize(groups)[0]
    mem = [np.flatnonzero(ids == g) for g in range(ids.max() + 1)]
    rng = np.random.default_rng(0)
    return [np.concatenate([mem[g] for g in rng.integers(0, len(mem), len(mem))]) for _ in range(n)]


def diff_ci(y, a, b, boot):
    lo, hi = np.percentile([auroc(y[s], a[s]) - auroc(y[s], b[s]) for s in boot], [2.5, 97.5])
    return f"{auroc(y, a) - auroc(y, b):+.3f} ({lo:+.3f} to {hi:+.3f}){'*' if lo > 0 or hi < 0 else ''}"


def unified_rows(answers, cands, truth):
    """answers: (V,) mapped answers of one item; rows over candidates: features 1[y_k = c], target 1[c true]."""
    X = np.array([[float(a == c) for a in answers] for c in cands])
    return X, np.array([float(c in truth) for c in cands])


def report(title, y, yt, conf, others, boot, extra=""):
    """RQ1/RQ2 style block: PCS vs each method, AUROC with paired CI, ECE, Brier."""
    out = [f"| {title} | PCS | {f(auroc(yt, conf))} | – | {f(ece(conf, yt))} | {f(brier(conf, yt))} |"]
    for k, q in others.items():
        out.append(f"| | {k} | {f(auroc(yt, q))} | {diff_ci(yt, conf, q, boot)} | {f(ece(q, yt))} | {f(brier(q, yt))} |")
    return out


HEAD = ["| LLM | Method | AUROC | PCS − method (95% CI) | ECE | Brier |", "|---|---|---|---|---|---|"]


# ------------------------------------------------------------------------------------------------ localization
def loc():
    from common import line_maps
    d = pd.read_parquet(J.WORK / "cases.parquet")
    flaws = [set(json.loads(x)) for x in d.flaws]
    cal, te = (d.split == "cal").to_numpy(), (d.split == "test").to_numpy()
    ci, ti = np.flatnonzero(cal), np.flatnonzero(te)
    boot = boot_sets(d.family.to_numpy()[ti])
    maps = line_maps(d)
    pos = {v: k for k, v in enumerate(VERSIONS)}

    def mapped(i, v, a):
        if a is None:
            return -1
        mp = maps[i].get(v) if v != "original" else None
        n = d.n_lines[i] if mp is None else len(mp)
        if not 1 <= a <= n:
            return -1
        x = a - 1 if mp is None else mp[a - 1]
        return -1 if x is None else x

    res, t1, t2, t4, ctrl, sec, A_all, acc_cal = {}, [], [], [], [], [], {}, {}
    for m in MODELS:
        S = [[[] for _ in range(V)] for _ in range(len(d))]          # all 5 mapped samples per version
        RAW = {}
        from api_run import answer_line as api_line
        for r in map(json.loads, open(API_DIR / f"{m}.jsonl")):
            if r["id"].startswith("smp|"):
                _, _, i, v, k = r["id"].split("|")
                if v == "original":
                    RAW[(int(i), int(k))] = r["raw"]
                S[int(i)][pos[v]].append((int(k), mapped(int(i), v, api_line(r["raw"]))))
        S = [[[x for _, x in sorted(c)] for c in row] for row in S]
        A = np.array([[s[0] if s else -1 for s in row] for row in S])  # R = 1: first sample
        A_all[m] = A
        y0 = A[:, 0]
        ok = np.array([y0[i] >= 0 and y0[i] in flaws[i] for i in range(len(d))], float)
        acc_cal[m] = ok[cal].mean()
        # weights (R = 1) and the R = 5 variant
        Xc, tc, X5, cands = [], [], [], []
        for i in ci:
            c = range(d.n_lines[i])
            x, t = unified_rows(A[i], c, flaws[i])
            Xc.append(x), tc.append(t)
            X5.append(np.array([[Counter(S[i][k])[cc] / 5 for k in range(V)] for cc in c]))
        Xc, tc, X5 = np.vstack(Xc), np.concatenate(tc), np.vstack(X5)
        w, w5 = fit_single(Xc, tc), fit_single(X5, tc)
        F = (A == y0[:, None]) & (y0[:, None] >= 0)                    # indicator features for the prediction
        conf = F.astype(float) @ w
        F5 = np.array([[Counter(S[i][k])[y0[i]] / 5 if y0[i] >= 0 else 0 for k in range(V)] for i in range(len(d))])
        conf5 = F5 @ w5
        lr = LogisticRegression(max_iter=2000).fit(Xc, tc)
        conf_lr = np.where(y0 >= 0, lr.predict_proba(F.astype(float))[:, 1], 0)
        cal_auc = [auroc(ok[cal], F[cal, k].astype(float)) for k in range(V)]
        best = int(np.argmax(cal_auc[1:])) + 1
        # matched self-consistency: samples 0-4 (K = 5 run) + 5-8 (unified run), test only
        extra = {}
        sc_n = []
        sc = np.zeros(len(d))
        for i in ti:
            s = S[i][0] + [extra.get(i, {}).get(k, None) for k in range(5, 9) if k in extra.get(i, {})]
            sc_n.append(len(s))
            sc[i] = np.mean([x == y0[i] for x in s[1:]]) if y0[i] >= 0 else 0
        yt0 = y0[ti]
        others = {f"Self-consistency, matched ({min(sc_n)}–{max(sc_n)} samples)": sc[ti]}
        yt, ct = ok[ti], conf[ti]
        res[m] = (yt, ct)
        EXPORT[("single", m)] = dict(yt=yt, pcs=ct, groups=d.family.to_numpy()[ti], name=NAMES[m],
                                     samples=[list(S[i][0]) for i in ti], raw=[[RAW.get((i, k), "") for k in range(9)] for i in ti],
                                     ids=ti, F=F[ti].astype(float), Xc=Xc, tc=tc, w=w, n_lines=d.n_lines.to_numpy()[ti])
        confc = F.astype(float) @ fit_single(F[cal].astype(float), ok[cal])     # weights fitted to correctness
        CORR.append(("Localization", NAMES[m], auroc(yt, sc[ti]), auroc(yt, ct), auroc(yt, confc[ti]), diff_ci(yt, confc[ti], ct, boot), diff_ci(yt, confc[ti], sc[ti], boot)))
        t1.append(f"| {NAMES[m]} | {yt.mean():.3f} | {f(auroc(yt, sc[ti]))} | **{f(auroc(yt, ct))}** | "
                  f"{diff_ci(yt, ct, sc[ti], boot)} | {f(ece(ct, yt))} / {f(brier(ct, yt))} | {(ct == 0).mean():.0%} |")
        t2 += report(NAMES[m], None, yt, ct, others, boot)
        ctrl.append(f"| {NAMES[m]} | **{f(auroc(yt, ct))}** | {f(auroc(yt, (F[ti].astype(float)).mean(1)))} | "
                    f"{MR_COLS.get(VERSIONS[best], VERSIONS[best])}: {f(auroc(yt, F[ti, best].astype(float)))} | "
                    f"{f(auroc(yt, conf_lr[ti]))} | – |")
        t4.append((m, [auroc(yt, F[ti, k].astype(float)) for k in range(1, V)], [cal_auc[k] for k in range(1, V)],
                   auroc(yt, ct), w))
        # secondary: line-level AUROC of s(c), top-1 / top-5 of the consensus argmax
        sl, tl, top1, top5 = [], [], [], []
        for i in ti:
            x, t = unified_rows(A[i], range(d.n_lines[i]), flaws[i])
            s = x @ w
            sl.append(s), tl.append(t)
            order = np.argsort(-s, kind="stable")
            top1.append(t[order[0]]), top5.append(t[order[:5]].max())
        sec.append(f"| {NAMES[m]} | {f(auroc(np.concatenate(tl), np.concatenate(sl)))} | {np.mean(top1):.3f} | "
                   f"{np.mean(top5):.3f} | {yt.mean():.3f} |")
    # RQ3: several models
    t3 = []
    for c in [c for n in (2, 3) for c in combinations(MODELS, n)]:
        O = np.stack([A_all[m][:, 0] for m in c], 1)
        comb = np.full(len(d), -1)
        for i in range(len(d)):
            v = pd.Series(O[i][O[i] >= 0]).value_counts()
            if len(v):
                tied = set(v.index[v == v.max()])
                comb[i] = O[i, max((k for k in range(len(c)) if O[i, k] in tied), key=lambda k: acc_cal[c[k]])]
        ok = np.array([comb[i] >= 0 and comb[i] in flaws[i] for i in range(len(d))], float)
        mv = np.where(comb >= 0, (O == comb[:, None]).mean(1), 0)
        Xc, tc = [], []
        for i in ci:
            Xc.append(np.stack([unified_rows(A_all[m][i], range(d.n_lines[i]), flaws[i])[0] for m in c], 1))
            tc.append(np.array([float(cc in flaws[i]) for cc in range(d.n_lines[i])]))
        w, a = fit_joint(np.vstack(Xc), np.concatenate(tc))
        X = np.stack([((A_all[m] == comb[:, None]) & (comb[:, None] >= 0)).astype(float) for m in c], 1)
        p = np.einsum("nlm,l,m->n", X, a, w)
        t3.append(f"| {'+'.join(SHORT[m] for m in c)} | {ok[ti].mean():.3f} | {f(auroc(ok[ti], mv[ti]))} | "
                  f"**{f(auroc(ok[ti], p[ti]))}** | {diff_ci(ok[ti], p[ti], mv[ti], boot)} |")
        EXPORT[("multi", c)] = dict(yt=ok[ti], pcs=p[ti], mv=mv[ti], comb=comb[ti])
    mr = list(MR_COLS.values())
    out = ["# Unified PCS, bug localization (R = 1, tau = 1; test 4,568 cases)", "",
           "Prediction = the original prompt's sample; AUROC for 'the prediction is a flaw line'. * = 95% CI excludes 0.", "",
           "## RQ1: PCS vs matched self-consistency (same 9-query budget)", "",
           "| LLM | Sampled acc. | Self-consistency | PCS | PCS − SC (95% CI) | PCS ECE / Brier | conf = 0 |",
           "|---|---|---|---|---|---|---|", *t1, "",
           "## RQ2: PCS vs black-box confidence methods", "", *HEAD, *t2, "",
           "## RQ3: several models (combined prediction = majority of sampled originals)", "",
           "| LLMs | Acc. | MV | PCS | PCS − MV (95% CI) |", "|---|---|---|---|---|", *t3, "",
           "## RQ4: each version alone (test AUROC; calibration AUROC below) vs PCS", "",
           "| LLM | " + " | ".join(mr) + " | PCS |", "|" + "---|" * (len(mr) + 2)]
    for m, te_, ca, p, _ in t4:
        out += [f"| {SHORT[m]} test | " + " | ".join(f(x) for x in te_) + f" | {f(p)} |",
                f"| {SHORT[m]} cal | " + " | ".join(f(x) for x in ca) + " | |"]
    out += ["", "Weights (No MR, " + ", ".join(mr) + "): " + "; ".join(f"{SHORT[m]} " + ", ".join(f"{x:.2f}" for x in w)
                                                                   for m, *_, w in t4), "",
            "## Controls", "", "| LLM | PCS | Uniform weights | Best single MR (chosen on calibration) | Logistic regression | "
            "R = 5 (R5 − R1, 95% CI) |", "|---|---|---|---|---|---|", *ctrl, "",
            "## Secondary: line-level", "", "| LLM | Line-level AUROC of s(c) | Consensus top-1 | Consensus top-5 | "
            "Sampled-answer acc. |", "|---|---|---|---|---|", *sec, ""]
    (RESULTS / f"unified_nct{SUFFIX}.md").write_text("\n".join(out))
    print("\n".join(out))


# ------------------------------------------------------------------------------------------------ classification
def cls():
    from make_fresh import TABLE
    cal = pd.read_csv(split_file(0), index_col="idx").sort_index()
    fresh = pd.read_csv(TABLE, index_col="idx").sort_index()
    ytr, y = cal.is_vulnerable.astype(int).to_numpy(), fresh.is_vulnerable.astype(int).to_numpy()
    boot = boot_sets(fresh.group.to_numpy())
    t1, t2, t3, t4, ctrl, sec, Ls, acc_cal = [], [], [], [], [], [], {}, {}
    for m in MODELS:
        R, RAW = {}, {}
        from ct_freetext_gen import parse as lab
        for r in map(json.loads, open(API_DIR / f"{m}.jsonl")):
            if r["id"].startswith("ct|"):
                _, sp_, i, v, k = r["id"].split("|")
                if sp_ == "fresh" and v == "original":
                    RAW[(int(i), int(k))] = r["raw"]
                x = lab(r["raw"])
                R[(sp_, int(i), v, int(k))] = -1 if x is None else x
        grab = lambda s, idx: np.array([[R.get((s, int(i), v, 0), -1) for v in VERSIONS] for i in idx])
        Ltr, L = grab("cal", cal.index), grab("fresh", fresh.index)
        Ls[m] = (Ltr, L)
        rows = lambda Lx, yx: (np.vstack([np.stack([(Lx == 1), (Lx == 0)], 1).reshape(-1, V)]).astype(float),
                               np.stack([yx == 1, yx == 0], 1).reshape(-1).astype(float))
        Xc, tc = rows(Ltr, ytr)
        w = fit_single(Xc, tc)
        F = lambda Lx: ((Lx == Lx[:, :1]) & (Lx[:, :1] >= 0)).astype(float)
        conf, conf_tr = F(L) @ w, F(Ltr) @ w
        ok, ok_tr = (L[:, 0] == y).astype(float), (Ltr[:, 0] == ytr).astype(float)
        acc_cal[m] = ok_tr.mean()
        sv = (L == 1).astype(float) @ w                               # class-ranking score s(Vulnerable)
        lr = LogisticRegression(max_iter=2000).fit(Xc, tc)
        conf_lr = np.where(L[:, 0] >= 0, lr.predict_proba(F(L))[:, 1], 0)
        cal_auc = [auroc(ok_tr, F(Ltr)[:, k]) for k in range(V)]
        best = int(np.argmax(cal_auc[1:])) + 1
        n_sc = [sum((("fresh", int(i), "original", k) in R) for k in range(9)) for i in fresh.index]
        sc = np.array([np.mean([R.get(("fresh", int(i), "original", k), -2) == L[j, 0] for k in range(1, 9)])
                       if L[j, 0] >= 0 else 0 for j, i in enumerate(fresh.index)])
        toconf = lambda pv: np.where(L[:, 0] == 1, pv, np.where(L[:, 0] == 0, 1 - pv, 0))
        others = {f"Self-consistency, matched ({min(n_sc)}–{max(n_sc)} samples)": sc}
        confc = F(L) @ fit_single(F(Ltr), ok_tr)                       # weights fitted to correctness
        CORR.append(("Classification", NAMES[m], auroc(ok, sc), auroc(ok, conf), auroc(ok, confc), diff_ci(ok, confc, conf, boot), diff_ci(ok, confc, sc, boot)))
        EXPORT[("single", m)] = dict(yt=ok, pcs=conf, groups=fresh.group.to_numpy(), name=NAMES[m],
                                     samples=[[R.get(("fresh", int(i), "original", k), -1) for k in range(9)] for i in fresh.index],
                                     raw=[[RAW.get((int(i), k), "") for k in range(9)] for i in fresh.index],
                                     ids=np.array([int(i) for i in fresh.index]), F=F(L), Xc=Xc, tc=tc, w=w)
        t1.append(f"| {NAMES[m]} | {ok.mean():.3f} | {f(auroc(ok, sc))} | **{f(auroc(ok, conf))}** | {diff_ci(ok, conf, sc, boot)} | "
                  f"{f(ece(conf, ok))} / {f(brier(conf, ok))} |")
        t2 += report(NAMES[m], None, ok, conf, others, boot)
        ctrl.append(f"| {NAMES[m]} | **{f(auroc(ok, conf))}** | {f(auroc(ok, F(L).mean(1)))} | "
                    f"{MR_COLS.get(VERSIONS[best], VERSIONS[best])}: {f(auroc(ok, F(L)[:, best]))} | {f(auroc(ok, conf_lr))} |")
        t4.append((m, [auroc(ok, F(L)[:, k]) for k in range(1, V)], [cal_auc[k] for k in range(1, V)], auroc(ok, conf), w))
        sec.append(f"| {NAMES[m]} | {f(auroc(y, (L[:, 0] == 1).astype(float)))} | {f(auroc(y, sv))} | {diff_ci(y, sv, (L[:, 0] == 1).astype(float), boot)} |")
    for c in [c for n in (2, 3) for c in combinations(MODELS, n)]:
        def combine(idx):
            O = np.stack([Ls[m][idx][:, 0] for m in c], 1)
            comb = np.full(len(O), -1)
            for i in range(len(O)):
                v = pd.Series(O[i][O[i] >= 0]).value_counts()
                if len(v):
                    tied = set(v.index[v == v.max()])
                    comb[i] = O[i, max((k for k in range(len(c)) if O[i, k] in tied), key=lambda k: acc_cal[c[k]])]
            return O, comb
        _, comb_tr = combine(0)
        O, comb = combine(1)
        ok = (comb == y).astype(float)
        mv = np.where(comb >= 0, (O == comb[:, None]).mean(1), 0)
        Xc = np.stack([np.stack([(Ls[m][0] == 1), (Ls[m][0] == 0)], 1).reshape(-1, V) for m in c], 1).astype(float)
        tc = np.stack([ytr == 1, ytr == 0], 1).reshape(-1).astype(float)
        w, a = fit_joint(Xc, tc)
        X = np.stack([((Ls[m][1] == comb[:, None]) & (comb[:, None] >= 0)).astype(float) for m in c], 1)
        p = np.einsum("nlm,l,m->n", X, a, w)
        t3.append(f"| {'+'.join(SHORT[m] for m in c)} | {ok.mean():.3f} | {f(auroc(ok, mv))} | **{f(auroc(ok, p))}** | "
                  f"{diff_ci(ok, p, mv, boot)} |")
        EXPORT[("multi", c)] = dict(yt=ok, pcs=p, mv=mv, comb=comb)
    mr = list(MR_COLS.values())
    out = ["# Unified PCS, vulnerability classification (R = 1, tau = 1; test 308 functions)", "",
           "Prediction = the original prompt's sampled label; AUROC for 'the prediction is right'. * = 95% CI excludes 0.", "",
           "## RQ1: PCS vs matched self-consistency (same 9-query budget)", "",
           "| LLM | Sampled acc. | Self-consistency | PCS | PCS − SC (95% CI) | PCS ECE / Brier |", "|---|---|---|---|---|---|",
           *t1, "", "## RQ2: PCS vs confidence methods", "", *HEAD, *t2, "",
           "## RQ3: several models (combined prediction = majority of sampled originals)", "",
           "| LLMs | Acc. | MV | PCS | PCS − MV (95% CI) |", "|---|---|---|---|---|", *t3, "",
           "## RQ4: each version alone (test AUROC; calibration AUROC below) vs PCS", "",
           "| LLM | " + " | ".join(mr) + " | PCS |", "|" + "---|" * (len(mr) + 2)]
    for m, te_, ca, p, _ in t4:
        out += [f"| {SHORT[m]} test | " + " | ".join(f(x) for x in te_) + f" | {f(p)} |",
                f"| {SHORT[m]} cal | " + " | ".join(f(x) for x in ca) + " | |"]
    out += ["", "Weights (No MR, " + ", ".join(mr) + "): " + "; ".join(f"{SHORT[m]} " + ", ".join(f"{x:.2f}" for x in w)
                                                                   for m, *_, w in t4), "",
            "## Controls", "", "| LLM | PCS | Uniform weights | Best single MR (chosen on calibration) | Logistic regression |",
            "|---|---|---|---|---|", *ctrl, "",
            "## Secondary: class-ranking AUROC (old metric, s(Vulnerable) vs the true label)", "",
            "| LLM | Original label alone | PCS | PCS − original (95% CI) |", "|---|---|---|---|", *sec, ""]
    (RESULTS / f"unified_ct{SUFFIX}.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["loc", "cls"], required=True)
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()
    if args.models:
        MODELS[:] = args.models
    loc() if args.task == "loc" else cls()
    (RESULTS / f"corrfit_{args.task}{SUFFIX}.json").write_text(json.dumps(CORR))
    import pickle
    pickle.dump(EXPORT, open(API_DIR.parent / f"export_{args.task}{SUFFIX}.pkl", "wb"))
