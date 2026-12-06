"""All PCS and matched self-consistency queries of the three API models for both code tasks (Sec. 5.2).

    OPENROUTER_API_KEY=... python code/api_run.py --model haiku --unified [--budget 5]
        ->  data/api_runs/unified/<model>.jsonl   (one row per call: id, raw reply, tokens, cost)

Job ids: ct|<fresh|cal>|<function idx>|<version>|<sample> (vulnerability classification) and
smp|<cal|test>|<case idx>|<version>|<sample> (bug localization). Every version gets one sample at temperature 1
(sample 0, the PCS answer); the original prompt of every test item gets 8 more (matched self-consistency, 9 in total).
Reasoning is off; Claude Haiku 5.5 takes no temperature and uses the provider default. Resumes from saved rows;
--budget stops the run once the recorded cost passes it. The key is read from OPENROUTER_API_KEY, a .env file in the
package root, or ~/.openrouter_key, and is never printed or stored.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import threading
import time

import numpy as np
import pandas as pd
import requests

import juliet_locate as J
from ct_freetext_gen import SETS
from evaluate import ROOT, VERSIONS, split_file
from llm_label import PROMPTS, SYSTEM as CT_SYSTEM
from make_fresh import TABLE
from config import DATA

OUT = DATA / "api_runs"
URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS = {"haiku": "anthropic/claude-haiku-5.5", "deepseek": "deepseek/deepseek-v4.1-flash", "qwen38": "qwen/qwen3.8-flash"}
NO_TEMPERATURE = {"haiku"}
REASONING = {"off": ({"enabled": False}, 32)}
TAU = 1.0
MAX_OUT = {"haiku": 160, "qwen38": 96}        # Haiku often explains before (or instead of) the tag; 32 tokens cut a third of answers off


def answer_line(raw: str):
    """<line>N</line>, else 'line N' in prose, else a bare number; never just any number in an explanation."""
    m = re.search(r"<line>\s*(\d+)", raw) or re.search(r"\blines?\s*(\d+)", raw, re.I) or re.fullmatch(r"\s*(\d+)\s*", raw)
    return int(m.group(1)) if m else None


def endpoint(model):
    """(chat completions URL, key)."""
    return URL, key()


def key():
    f, env = Path.home() / ".openrouter_key", Path(__file__).resolve().parents[1] / ".env"
    dotenv = {}
    if env.exists():
        dotenv = dict(l.split("=", 1) for l in env.read_text().splitlines() if "=" in l and not l.startswith("#"))
    k = (os.environ.get("OPENROUTER_API_KEY") or dotenv.get("OPENROUTER_API_KEY") or dotenv.get("API_KEY")
         or (f.read_text() if f.exists() else ""))
    k = k.strip().strip("\"'")
    if not k:
        raise SystemExit("no OpenRouter key: set OPENROUTER_API_KEY or write it to ~/.openrouter_key")
    return k


def jobs_unified():
    """Unified PCS: 1 sample per version at tau for every item (sample 0), plus matched
    self-consistency = 8 more samples of the original prompt on the test items (samples 1-8). Same prompts and splits."""
    out = []
    index = {"fresh": pd.read_csv(TABLE, index_col="idx").sort_index().index,
             "cal": pd.read_csv(split_file(0), index_col="idx").sort_index().index}
    for s, idx in index.items():
        for v in VERSIONS:
            code = pd.read_parquet(ROOT / SETS[s] / f"{v}.parquet").func_body
            for i in idx:
                user = PROMPTS["v1"][0].format(code=code[i])
                n = 9 if (s == "fresh" and v == "original") else 1
                out += [(f"ct|{s}|{int(i)}|{v}|{k}", CT_SYSTEM, user, "sample") for k in range(n)]
    d = pd.read_parquet(J.WORK / "cases.parquet")
    for i in np.flatnonzero(d.split.isin(["cal", "test"])):
        r = d.iloc[i]
        mrs = json.loads(r.mrs)
        for v in VERSIONS:
            user = J.PROMPT.format(code=J.numbered(r.input if v == "original" else mrs[v]))
            n = 9 if (r.split == "test" and v == "original") else 1
            out += [(f"smp|{r.split}|{i}|{v}|{k}", J.SYSTEM, user, "sample") for k in range(n)]
    return out


def call(sess, model, reasoning, system, user, kind):
    eff, max_tokens = REASONING[reasoning]
    if reasoning == "off":
        max_tokens = MAX_OUT.get(model, max_tokens)
    body = {"model": MODELS[model], "max_tokens": max_tokens, "reasoning": eff, "usage": {"include": True},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    url, k = endpoint(model)
    if model not in NO_TEMPERATURE:
        body["temperature"] = TAU if kind == "sample" else 0.0
    for attempt in range(8):
        try:
            r = sess.post(url, json=body, headers={"Authorization": f"Bearer {k}"}, timeout=180)
            if r.status_code == 200 and "choices" in (j := r.json()):
                u = j.get("usage", {})
                return {"raw": j["choices"][0]["message"].get("content") or "",
                        "finish": j["choices"][0].get("finish_reason"), "in": u.get("prompt_tokens"),
                        "out": u.get("completion_tokens"),
                        "reason": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                        "cost": u.get("cost"), "provider": j.get("provider"), "served_model": j.get("model")}
            if r.status_code in (400, 401, 402, 403):
                raise SystemExit(f"HTTP {r.status_code}: {r.text[:300]}")
        except requests.RequestException:
            pass
        time.sleep(min(60, 2 ** attempt) + random.random())
    return None


def run(a):
    path = OUT / ("unified" if a.unified else a.reasoning) / f"{a.model}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(path)] if path.exists() else []
    done, spent = {r["id"] for r in rows}, sum(r.get("cost") or 0 for r in rows)
    todo = [j for j in jobs_unified() if j[0] not in done]
    print(f"{a.model}/{a.reasoning}: {len(todo)} calls to make, ${spent:.2f} spent so far", flush=True)
    sess = requests.Session()
    lock, n, stop = threading.Lock(), 0, threading.Event()
    pace, nxt = threading.Lock(), [time.monotonic()]

    def one(job):
        if stop.is_set():
            return
        if a.rpm:                                    # space the calls out to stay under a requests-per-minute limit
            with pace:
                wait, nxt[0] = nxt[0] - time.monotonic(), max(nxt[0], time.monotonic()) + 60 / a.rpm
            time.sleep(max(0, wait))
        res = call(sess, a.model, a.reasoning, *job[1:])
        if res is not None:
            return {"id": job[0], **res}

    with ThreadPoolExecutor(a.workers) as ex, open(path, "a", encoding="utf-8") as f:
        for fut in as_completed([ex.submit(one, j) for j in todo]):
            r = fut.result()
            if r is None:
                continue
            with lock:
                f.write(json.dumps(r) + "\n")
                spent += r["cost"] or 0
                n += 1
                if n % 500 == 0:
                    f.flush()
                    print(f"{a.model}/{a.reasoning}: {n}/{len(todo)}  ${spent:.2f}", flush=True)
                if spent > a.budget and not stop.is_set():
                    stop.set()
                    print(f"budget ${a.budget} reached, stopping", flush=True)
    print(f"{a.model}/{a.reasoning}: finished {n} calls, ${spent:.2f} in total", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--reasoning", choices=list(REASONING), default="off")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rpm", type=float, default=0, help="requests per minute cap (0 = none)")
    ap.add_argument("--budget", type=float, default=5.0, help="stop once this many dollars are recorded for this file")
    ap.add_argument("--unified", action="store_true", default=True, help="PCS + matched SC jobs (the paper's run)")
    a = ap.parse_args()
    run(a)


if __name__ == "__main__":
    main()
