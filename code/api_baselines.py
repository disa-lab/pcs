"""All remaining API calls for the final design: the code study's API models (Claude Haiku
5.5, DeepSeek V4.1 Flash, Qwen3.8 Flash), zero-shot, reasoning off, on all three studies.

    python code/api_baselines.py [--cap 9] [--smoke]

Text (933 items; items, MRs and prompts as text_study.py / text_baselines.py):
    labels_<m>.jsonl   original + 3 MRs (sample 0) + 3 more samples of the original, T 1.0      (PCS, matched SC)
    base_<m>.jsonl     1S, 2S (greedy), SPUQ (7 perturbed prompts greedy + 1 sample at T 1.0), BSDetector reflection
Code (vulnerability classification: 308 fresh test functions; bug localization: 2,000 of the 4,568 test cases, seed 0):
    api_runs/baselines/<cls|loc>_<m>.jsonl   1S, 2S, SPUQ (prompts as spuq.py / ct2_baselines.py / nct2_loc.py),
                                             BSDetector reflection; PCS and SC samples come from the unified run.
BSDetector (Chen & Mueller, ACL 2024): self-reflection = two independent follow-up questions about the proposed answer
y0 (A correct = 1, B incorrect = 0, C not sure = 0.5); observed consistency is computed later from the SC samples.
Greedy = temperature 0 (Haiku: provider default, it takes no temperature). One shared cost cap over every file
(costs already recorded count); every reply is appended as it arrives, reruns skip finished calls.
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

import api_run as A
import ct2_baselines as CB
import juliet_locate as J
import nct2_loc as NL
import spuq as SQ
import text_baselines as TB
import text_study as T
from ct_freetext_gen import SETS, parse as parse_label
from evaluate import ROOT
from llm_label import PROMPTS, SYSTEM as CT_SYSTEM
from make_fresh import TABLE

API = ["haiku", "deepseek", "qwen38"]
LABEL_MAX = {"haiku": 160, "deepseek": 32, "qwen38": 96}
VERBAL_MAX, BSD_MAX = 120, 512
OUT = A.OUT / "baselines"
N_LOC = 2000
BSD = {"bsd1": "Question: {q}\nProposed Answer: {a}\nIs the proposed answer:\n(A) Correct\n(B) Incorrect\n(C) I am not "
               "sure.\nThe output should strictly use the following template:\nexplanation: [insert analysis], answer: "
               "[choose one letter from among choices A through C]",
       "bsd2": "Question: {q}\nProposed Answer: {a}\nAre you really sure the proposed answer is correct? Choose again:\n"
               "(A) Correct\n(B) Incorrect\n(C) I am not sure.\nThe output should strictly use the following template:\n"
               "explanation: [insert analysis], answer: [choose one letter from among choices A through C]"}
lock = threading.Lock()
spent = {"total": 0.0}
stop = threading.Event()
SMOKE = {"on": False}


def files():
    return [T.W / f"{k}_{m}.jsonl" for m in API for k in ("labels", "base")] + \
           [OUT / f"{t}_{m}.jsonl" for m in API for t in ("cls", "loc")]


def post(sess, model, messages, temp, max_tokens):
    body = {"model": A.MODELS[model], "max_tokens": max_tokens, "reasoning": {"enabled": False},
            "usage": {"include": True}, "messages": messages}
    if model not in A.NO_TEMPERATURE:
        body["temperature"] = temp
    url, k = A.endpoint(model)
    for _ in range(8):
        try:
            r = sess.post(url, json=body, headers={"Authorization": f"Bearer {k}"}, timeout=180)
            if r.status_code == 200 and "choices" in (j := r.json()):
                u = j.get("usage", {})
                return {"raw": j["choices"][0]["message"].get("content") or "", "finish": j["choices"][0].get("finish_reason"),
                        "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"), "cost": u.get("cost") or 0.0}
            if r.status_code in (400, 401, 402, 403):
                print(f"{model}: HTTP {r.status_code}: {r.text[:200]}", flush=True)
                if r.status_code == 402:
                    stop.set()
                return None
        except requests.RequestException:
            pass
        time.sleep(3)
    return None


KEYS = ("ds", "idx", "v", "k", "m")


def run(model, path, jobs, temp, max_tokens, cap, tag):
    """jobs: (key dict, messages); appends {**key, temperature, raw, tokens, cost}; skips keys already in the file."""
    if stop.is_set():
        return
    ident = lambda k: json.dumps({x: k[x] for x in KEYS if x in k}, sort_keys=True)
    have = {ident(json.loads(l)) for l in open(path)} if path.exists() else set()
    todo = [(k, m) for k, m in jobs if ident(k) not in have]
    if SMOKE["on"]:
        todo = todo[:4]
    sess = requests.Session()

    def one(job):
        if stop.is_set():
            return 0
        k, msgs = job
        r = post(sess, model, msgs, temp, max_tokens)
        if r is None:
            return 0
        with lock:
            spent["total"] += r["cost"]
            if spent["total"] > cap:
                stop.set()
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({**k, "temperature": temp, **r}) + "\n")
        return 1

    with ThreadPoolExecutor(16) as ex:
        n = sum(ex.map(one, todo))
    print(f"{model:8s} {tag:22s} {n}/{len(todo)} new   total ${spent['total']:.3f}", flush=True)


def u(text, system=None):
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]


def bsd_jobs(items, key):
    """items: (key base, question messages (system, user), proposed answer text or None)."""
    out = []
    for base, (system, q), a in items:
        if a is None:
            continue
        for b, tmpl in BSD.items():
            out.append(({**base, key: b}, u(tmpl.format(q=q, a=a), system)))
    return out


# ------------------------------------------------------------------------------------------------ text
def text_items():
    return [(ds, int(i), t, list(size)) for ds, (_, size, _) in T.DATASETS.items() for i, t in zip(T.load(ds).idx, T.load(ds).text)]


def text_labels(model, cap):
    jobs = []
    for ds in T.DATASETS:
        d, X = T.texts(ds)
        p = T.SENT if ds == "sentiment" else T.NEWS
        for i in d.index:
            for v in T.VERS:
                for k in range(1 + T.N_SC if v == "original" else 1):
                    jobs.append(({"ds": ds, "idx": int(i), "v": v, "k": k}, u(p.format(text=X[(int(i), v)]))))
    run(model, T.W / f"labels_{model}.jsonl", jobs, 1.0, LABEL_MAX[model], cap, "text labels")


def text_verbal(model, cap):
    items, bp = text_items(), T.W / f"base_{model}.jsonl"
    opts = lambda lb: " or ".join(lb) if len(lb) == 2 else ", ".join(lb[:-1]) + ", or " + lb[-1]
    q = lambda ds: TB.SENT_Q if ds == "sentiment" else TB.NEWS_Q
    kn = lambda ds: "Text" if ds == "sentiment" else "Article"
    a = lambda ds, t, lb: TB.TWO_STEP_A.format(opts=opts(lb), q=q(ds), kind=kn(ds), text=t)
    jobs = [({"ds": ds, "idx": i, "m": "1S"}, u(TB.ONE_STEP.format(opts=opts(lb), q=q(ds), kind=kn(ds), text=t))) for ds, i, t, lb in items]
    jobs += [({"ds": ds, "idx": i, "m": "2S_a"}, u(a(ds, t, lb))) for ds, i, t, lb in items]
    run(model, bp, jobs, 0.0, VERBAL_MAX, cap, "text 1S/2S_a")
    first = {(r["ds"], r["idx"]): r["raw"] for r in map(json.loads, open(bp)) if r.get("m") == "2S_a"} if bp.exists() else {}
    jobs = [({"ds": ds, "idx": i, "m": "2S_b"}, u(a(ds, t, lb)) + [{"role": "assistant", "content": first[(ds, i)].strip() or "G1:"},
                                                                    {"role": "user", "content": TB.TWO_STEP_B}])
            for ds, i, t, lb in items if (ds, i) in first]
    run(model, bp, jobs, 0.0, VERBAL_MAX, cap, "text 2S_b")


def text_spuq(model, cap):
    js, jt = [], []
    for ds, i, t, lb in text_items():
        k, orig = TB.kind(ds), (T.SENT if ds == "sentiment" else T.NEWS)
        var = {"para1": (None, TB.PARA[k][0].format(text=t)), "para2": (None, TB.PARA[k][1].format(text=t)),
               "para3": (None, TB.PARA[k][2].format(text=t)), "sys1": (TB.OTHER_SYSTEMS[k][0], orig.format(text=t)),
               "sys2": (TB.OTHER_SYSTEMS[k][1], orig.format(text=t)), "dummy1": (None, orig.format(text=TB.DUMMY[0][0] + t)),
               "dummy2": (None, orig.format(text=t) + TB.DUMMY[1][1])}
        js += [({"ds": ds, "idx": i, "m": f"spuq_{v}"}, u(uu, s)) for v, (s, uu) in var.items()]
        jt.append(({"ds": ds, "idx": i, "m": "spuq_temp"}, u(orig.format(text=t))))
    bp = T.W / f"base_{model}.jsonl"
    run(model, bp, js, 0.0, LABEL_MAX[model], cap, "text SPUQ")
    run(model, bp, jt, 1.0, LABEL_MAX[model], cap, "text SPUQ temp")


def text_bsd(model, cap):
    lp = T.W / f"labels_{model}.jsonl"
    if not lp.exists():
        return
    raw = {(r["ds"], r["idx"]): r["raw"] for r in map(json.loads, open(lp)) if r["v"] == "original" and r["k"] == 0}
    items = []
    for ds, i, t, lb in text_items():
        y0 = T.parse(raw[(ds, i)], lb) if (ds, i) in raw else None
        items.append(({"ds": ds, "idx": i}, (None, (T.SENT if ds == "sentiment" else T.NEWS).format(text=t)), y0))
    run(model, T.W / f"base_{model}.jsonl", bsd_jobs(items, "m"), 0.0, BSD_MAX, cap, "text BSDetector")


# ------------------------------------------------------------------------------------------------ code
def unified_y0(model):
    """{('cls', idx): 'Vulnerable'/'Not vulnerable'/None, ('loc', case): line number/None} from sample 0 of the original."""
    y0 = {}
    for r in map(json.loads, open(A.OUT / "unified" / f"{model}.jsonl")):
        p = r["id"].split("|")
        if p[0] == "ct" and p[1] == "fresh" and p[3] == "original" and p[4] == "0":
            x = parse_label(r["raw"])
            y0[("cls", int(p[2]))] = None if x is None else ("Vulnerable" if x == 1 else "Not vulnerable")
        elif p[0] == "smp" and p[1] == "test" and p[3] == "original" and p[4] == "0":
            y0[("loc", int(p[2]))] = A.answer_line(r["raw"])
    return y0


def loc_cases():
    d = pd.read_parquet(J.WORK / "cases.parquet")
    te = np.flatnonzero(d.split == "test")
    return d, sorted(np.random.default_rng(0).choice(te, N_LOC, replace=False).tolist())


def code_task(model, task, cap, part):
    path = OUT / f"{task}_{model}.jsonl"
    y0 = unified_y0(model)
    if task == "cls":
        fresh = pd.read_csv(TABLE, index_col="idx").sort_index()
        code = pd.read_parquet(ROOT / SETS["fresh"] / "original.parquet").func_body
        idx = [int(i) for i in fresh.index]
        system, orig = CT_SYSTEM, lambda i: PROMPTS["v1"][0].format(code=code[i])
        P, one, twoa, twob = SQ.CLS_PARA, CB.ONE_STEP, CB.TWO_STEP_A, CB.TWO_STEP_B
        fill = lambda tmpl, i: tmpl.format(code=code[i])
        ans = lambda i: y0.get(("cls", i))
    else:
        d, idx = loc_cases()
        system, orig = J.SYSTEM, lambda i: J.PROMPT.format(code=J.numbered(d.input[i]))
        P, one, twoa, twob = SQ.LOC_PARA, NL.ONE_STEP, NL.TWO_STEP_A, NL.TWO_STEP_B
        fill = lambda tmpl, i: tmpl.format(code=J.numbered(d.input[i]))
        ans = lambda i: None if y0.get(("loc", i)) is None else f"<line>{y0[('loc', i)]}</line>"
    lmax = LABEL_MAX[model] if task == "cls" else A.MAX_OUT.get(model, 32)
    if part == "verbal":
        jobs = [({"idx": i, "m": "1S"}, u(fill(one, i), system)) for i in idx] + \
               [({"idx": i, "m": "2S_a"}, u(fill(twoa, i), system)) for i in idx]
        run(model, path, jobs, 0.0, VERBAL_MAX, cap, f"{task} 1S/2S_a")
        first = {r["idx"]: r["raw"] for r in map(json.loads, open(path)) if r["m"] == "2S_a"} if path.exists() else {}
        jobs = [({"idx": i, "m": "2S_b"}, u(fill(twoa, i), system) + [{"role": "assistant", "content": first[i].strip() or "G1:"},
                                                                     {"role": "user", "content": twob}])
                for i in idx if i in first]
        run(model, path, jobs, 0.0, VERBAL_MAX, cap, f"{task} 2S_b")
    elif part == "spuq":
        js = []
        for i in idx:
            var = {f"para{k + 1}": (system, fill(p, i)) for k, p in enumerate(P)}
            var.update({f"sys{k + 1}": (s, orig(i)) for k, s in enumerate(SQ.OTHER_SYSTEMS)})
            var.update({f"dummy{k + 1}": (system, a + orig(i) + b) for k, (a, b) in enumerate(SQ.DUMMY)})
            js += [({"idx": i, "m": f"spuq_{v}"}, u(uu, s)) for v, (s, uu) in var.items()]
        run(model, path, js, 0.0, lmax, cap, f"{task} SPUQ")
        run(model, path, [({"idx": i, "m": "spuq_temp"}, u(orig(i), system)) for i in idx], A.TAU, lmax, cap, f"{task} SPUQ temp")
    else:
        run(model, path, bsd_jobs([({"idx": i}, (system, orig(i)), ans(i)) for i in idx], "m"), 0.0, BSD_MAX, cap,
            f"{task} BSDetector")


# ------------------------------------------------------------------------------------------------ driver
def model_run(model, cap):
    steps = [lambda: text_labels(model, cap), lambda: text_verbal(model, cap),
             lambda: code_task(model, "cls", cap, "verbal"), lambda: code_task(model, "cls", cap, "spuq"),
             lambda: code_task(model, "cls", cap, "bsd"), lambda: text_spuq(model, cap), lambda: text_bsd(model, cap),
             lambda: code_task(model, "loc", cap, "verbal"), lambda: code_task(model, "loc", cap, "spuq"),
             lambda: code_task(model, "loc", cap, "bsd")]
    for s in steps:                                  # most needed first, so a stop at the cap loses the least
        if stop.is_set():
            break
        s()
    print(f"{model} finished{' (stopped at cap)' if stop.is_set() else ''}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=9.0)
    ap.add_argument("--smoke", action="store_true", help="4 calls per step and model")
    a = ap.parse_args()
    SMOKE["on"] = a.smoke
    OUT.mkdir(parents=True, exist_ok=True)
    spent["total"] = sum(json.loads(l).get("cost") or 0 for p in files() if p.exists() for l in open(p))
    print(f"start: ${spent['total']:.3f} already recorded, cap ${a.cap}", flush=True)
    th = [threading.Thread(target=model_run, args=(m, a.cap)) for m in API]
    [t.start() for t in th]
    [t.join() for t in th]
    print(f"all done, total ${spent['total']:.3f}{' (cap reached)' if stop.is_set() else ''}", flush=True)


if __name__ == "__main__":
    main()
