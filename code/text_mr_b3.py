"""Text metamorphic rewrites M1-M3 used in the paper: GPT-6 Luna with the B3 prompts, and their check by a judge model.

    python code/text_mr_b3.py gen      # M1-M3 for all 933 texts via OpenRouter -> data/text_study/mr.jsonl (included)
    python code/text_mr_b3.py judge    # Gemma 4 31B judge on the 150 checked rewrites -> data/text_study/judge_gemma.jsonl
    python code/text_mr_b3.py summary  # meaning preserved / label kept per relation, from judge_gemma.jsonl

Generator: openai/gpt-6-luna on OpenRouter, reasoning off, no temperature parameter (the model takes none), max_tokens
1500. The rewritten text is everything after "new text:" (text_study.mr_text). If the provider's content filter
rejects a text, the item is retried; if it is still rejected, the row has raw "" and the original text is used.
These prompts ask for one edit in every eligible sentence ("B3" edit budget; the same prompts are the default of
pcs-annotator 2.1.0, pcs_annotator.transforms.text).

Judge: google/gemma-4-31B-it served locally with vLLM (OpenAI-compatible endpoint, JUDGE_URL, default
http://127.0.0.1:8011/v1), temperature 0, seed 0; if the reply has no answer tags within 64 tokens, asked again with 1024.
Sample: 50 rewrites per relation (seed 0; Gossipcop 17, Politifact 17, Sentiment 16), the items in judge_gemma.jsonl.

The API models' labels on these rewrites are collected by api_baselines.py (text labels), as for the original texts.
"""
import argparse
import json
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import text_study as T

LUNA = "openai/gpt-6-luna"
JUDGE_URL = os.environ.get("JUDGE_URL", "http://127.0.0.1:8011/v1")
JUDGE_MODEL = "google/gemma-4-31B-it"

PROMPTS = {
    "mr1": """Rewrite the text below so that some sentences change voice (active to passive, or passive to active), while the meaning stays exactly the same.

Rules:
1. Change the voice of every eligible sentence; leave a sentence unchanged only if its voice cannot be changed. Copy everything else word for word.
2. Only rearrange the words of those sentences. Do not replace words with other words.
3. Keep every fact, person, number, date, title and the tense unchanged. Do not add or remove information.
4. Leave headlines, questions and text inside quotation marks unchanged.

Example:
Original: The committee approved the plan.
Rewritten: The plan was approved by the committee.

Provide only the revised text, starting with the term “new text:”

Original Text:
{text}""",
    "mr2": """Rewrite the text below so that every eligible sentence gets one affirmative phrase turned into a double negation, while the meaning stays exactly the same. Copy everything else word for word.

A double negation has TWO negative parts that cancel out. Use only these safe forms:
A. "did not fail to" + verb: "met" -> "did not fail to meet"; "has kept" -> "has not failed to keep".
B. "not" + the exact opposite word: "won" -> "did not lose"; "is good" -> "is not bad"; "remembered" -> "did not forget"; "is true" -> "is not false".
C. "not" + the same word with a negative prefix (un-, in-, im-, dis-): "is possible" -> "is not impossible"; "is likely" -> "is not unlikely"; "agreed" -> "did not disagree".
If you are unsure that a word has an exact opposite, use form A (for verbs) or C (for adjectives).

Never do this:
- Add one "not" without an opposite word: "spared him" -> "did not spare him" reverses the meaning.
- Use a word that is only roughly opposite: "teased" -> "not concealed", "dragged into a stalemate" -> "not ended" change the meaning.

Self-check every change before you answer: remove both negative parts from your new phrase. You must get back exactly the original phrase. If not, undo the change and pick another phrase.

Rules:
1. Change one phrase in every eligible sentence; leave a sentence unchanged only if no phrase in it fits form A or B. Always change at least one phrase; form A works for almost any past-tense verb.
2. Keep all names, numbers, dates, titles and text inside quotation marks unchanged.
3. Leave headlines, questions and sentences that are already negative unchanged.
4. Do not add or remove information, sentences or comments.

Example:
Original: The team won the final. The coach praised the players, and the fans were happy.
Rewritten: The team did not lose the final. The coach did not fail to praise the players, and the fans were not unhappy.

Provide only the revised text, starting with the term “new text:”

Original Text:
{text}""",
    "mr3": """Rewrite the text below by replacing a few words with true synonyms, while the meaning stays exactly the same.

Rules:
1. Replace one word in every eligible sentence; leave a sentence unchanged only if no word in it has a true synonym. Copy everything else word for word.
2. Each replacement must be a true synonym that means exactly the same in that sentence.
3. Never replace names, places, organisations, sports, products, numbers, dates or titles.
4. Leave text inside quotation marks unchanged. Do not add or remove information.

Example:
Original: The company bought a large building.
Rewritten: The company purchased a big building.

Provide only the revised text, starting with the term “new text:”

Original Text:
{text}""",
}
NAMES = {"mr1": "M1 voice change", "mr2": "M2 double negation", "mr3": "M3 synonym replacement"}

TASKS = {"gossipcop": "fake news detection (is this celebrity news article Real or Fake?)",
         "politifact": "fake news detection (is this political news statement Real or Fake?)",
         "sentiment": "sentiment classification (is the sentiment of the text Positive, Negative or Neutral?)"}
JUDGE_PROMPT = """You are checking a rewritten text used in a research experiment.

Task: {task}
The correct label of the ORIGINAL text is: {gold}

ORIGINAL:
{orig}

REWRITTEN:
{new}

Question 1: Does the rewritten text preserve the meaning of the original?
Question 2: Is "{gold}" still the correct label for the rewritten text?
Answer in exactly this format and nothing else: <meaning>yes|no</meaning><label>yes|no</label>"""


def luna(prompt):
    """One OpenRouter call -> (content, finish_reason, cost), or None if the content filter rejects the text."""
    import requests
    from api_run import key
    body = {"model": LUNA, "max_tokens": 1500, "reasoning": {"enabled": False}, "usage": {"include": True},
            "messages": [{"role": "user", "content": prompt}]}
    for _ in range(6):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=300,
                              headers={"Authorization": f"Bearer {key()}"})
            if r.status_code == 400 and "flagged" in r.text:
                return None
            if r.status_code in (401, 402, 403):
                raise SystemExit(f"HTTP {r.status_code}: {r.text[:200]}")
            j = r.json()
            if "choices" in j:
                c = j["choices"][0]
                return c["message"].get("content") or "", c.get("finish_reason"), j.get("usage", {}).get("cost") or 0
        except requests.RequestException:
            pass
    return None


def gen():
    out = T.W / "mr.jsonl"
    lock = threading.Lock()
    for attempt in range(3):                        # content-filter rejections are random: retry missing items
        have = T.rows(out, lambda r: (r["ds"], r["idx"], r["mr"]))
        jobs = [(ds, int(i), m, t) for ds in T.DATASETS for i, t in zip(T.load(ds).idx, T.load(ds).text)
                for m in PROMPTS if (ds, int(i), m) not in have]
        print(f"attempt {attempt + 1}: {len(jobs)} to generate", flush=True)
        if not jobs:
            break

        def one(j):
            ds, i, m, t = j
            r = luna(PROMPTS[m].format(text=t))
            if r is None:
                return
            with lock, open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(ds=ds, idx=i, mr=m, budget="B3", model=LUNA, prompt=f"B3_{m}", raw=r[0],
                                         finish=r[1], cost=r[2])) + "\n")

        with ThreadPoolExecutor(32) as ex:
            list(ex.map(one, jobs))
    have = T.rows(out, lambda r: (r["ds"], r["idx"], r["mr"]))
    with open(out, "a", encoding="utf-8") as fh:            # still rejected: empty rewrite = the original text
        for ds in T.DATASETS:
            for i in T.load(ds).idx:
                for m in PROMPTS:
                    if (ds, int(i), m) not in have:
                        fh.write(json.dumps(dict(ds=ds, idx=int(i), mr=m, budget="B3", model=LUNA, prompt=f"B3_{m}",
                                                 raw="", cost=0, fallback="content filter")) + "\n")


def parse_judge(raw):
    g = lambda t: (m.group(1).lower() if (m := re.search(rf"<{t}>\s*(yes|no)\s*</{t}>", raw or "", re.I)) else None)
    return g("meaning"), g("label")


def judge():
    import requests
    out = T.W / "judge_gemma.jsonl"
    items = [(r["ds"], r["idx"], r["rel"]) for r in map(json.loads, open(out))]   # the 150 sampled rewrites
    gold = {ds: dict(zip(T.load(ds).idx.astype(int), T.load(ds).label.astype(str))) for ds in T.DATASETS}
    V = {ds: T.texts(ds)[1] for ds in T.DATASETS}
    lock, rows = threading.Lock(), []

    def one(k):
        ds, i, m = k
        p = JUDGE_PROMPT.format(task=TASKS[ds], gold=gold[ds][i], orig=V[ds][(i, "original")], new=V[ds][(i, m)])
        for mt in (64, 1024):
            raw = requests.post(f"{JUDGE_URL}/chat/completions", timeout=900, json=dict(
                model=JUDGE_MODEL, temperature=0, max_tokens=mt, seed=0,
                messages=[{"role": "user", "content": p}])).json()["choices"][0]["message"]["content"]
            a, c = parse_judge(raw)
            if a and c:
                break
        with lock:
            rows.append(dict(ds=ds, idx=i, rel=m, budget="B3", judge="gemma", raw=raw, q1=a, q2=c, max_tokens=mt))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, items))
    out = T.W / "judge_gemma_rerun.jsonl"
    with open(out, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    print("->", out)


def summary(path=None):
    rows = [json.loads(l) for l in open(path or T.W / "judge_gemma.jsonl")]
    for m in PROMPTS:
        r = [x for x in rows if x["rel"] == m]
        c = Counter((x["q1"], x["q2"]) for x in r)
        q1, q2 = sum(x["q1"] == "yes" for x in r), sum(x["q2"] == "yes" for x in r)
        print(f"{NAMES[m]:24} n={len(r)}  meaning preserved {q1}/{len(r)} ({q1 / len(r):.0%})  "
              f"label kept {q2}/{len(r)} ({q2 / len(r):.0%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["gen", "judge", "summary"])
    {"gen": gen, "judge": judge, "summary": summary}[ap.parse_args().step]()
