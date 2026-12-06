"""Text classification data and metamorphic rewrites (Sec. 5.4, Appendix A.1, B.1-B.5).

    python code/text_study.py data    # sample Gossipcop, Politifact, Sentiment (needs the raw datasets in data/text_study/raw)
    python code/text_study.py mr      # first-version M1-M3: LLaMA-3.1-8B-Instruct at T 0.2 (GPU + transformers)
        ->  data/text_study/data/<dataset>.csv, data/text_study_original/mr.jsonl  (included; optional steps)

The M1-M3 rewrites the paper uses (GPT-6 Luna, B3 prompts) are made by text_mr_b3.py -> data/text_study/mr.jsonl.
PCS_TEXT_SET=original switches every text script to the first-version rewrites in data/text_study_original/.

The API models' labels and baselines on these texts are collected by api_baselines.py (labels_<model>.jsonl and
base_<model>.jsonl). Articles are cut to their first 400 words so that a rewrite fits the 800-token output limit.
Raw sources: FakeNewsNet (gossipcop / politifact news_article.json files under raw/fnn/x/) and the
Multiclass-Sentiment-Analysis training file (raw/sent/train_df.csv).
"""
import argparse
import glob
import json
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

from config import DATA as DATA_DIR


# Text set: "b3" (default; the paper: GPT-6 Luna rewrites, text_mr_b3.py) -> data/text_study/
#           "original" (first version: LLaMA-3.1-8B-Instruct rewrites, `mr` below) -> data/text_study_original/
# The datasets (data/text_study/data/) are the same for both; the labels and baselines of the original texts are the
# same API calls in both folders.
TEXT_SET = os.environ.get("PCS_TEXT_SET", "b3")
W = DATA_DIR / {"b3": "text_study", "original": "text_study_original"}[TEXT_SET]


RAW, DATA = DATA_DIR / "text_study" / "raw", DATA_DIR / "text_study" / "data"


SEED = 20261122


DATASETS = {"gossipcop": ("Gossipcop", {"Real": 198, "Fake": 195}, {"Real": 39, "Fake": 39}),
            "politifact": ("Politifact", {"Real": 66, "Fake": 69}, {"Real": 13, "Fake": 13}),
            "sentiment": ("Sentiment", {"Positive": 135, "Negative": 135, "Neutral": 135},
                          {"Positive": 26, "Negative": 26, "Neutral": 26})}


MR_MODEL = "unsloth/Llama-3.1-8B-Instruct"


VERS = ["original", "mr1", "mr2", "mr3"]


N_SC = 3          # extra samples of the original -> 4 queries, same as PCS


MR_PROMPTS = {
    "mr1": "Review the text below and transform all sentences by converting active voice to passive voice and vice versa, "
           "where appropriate.\nProvide only the revised text, starting with the term “new text:”\n\nOriginal Text:\n{text}",
    "mr2": "Review the text below and transform affirmative sentences into double negation sentences. (Double negation means "
           "using two negative elements within a clause or sentence, typically leading to a positive implication.) Ensure that "
           "the transformations maintain equivalent meanings.\nProvide only the revised text, starting with the term "
           "“new text:”\n\nOriginal Text:\n{text}",
    "mr3": "Review the text below and replace keywords with their synonyms. Ensure that the transformed sentences retain "
           "equivalent meanings.\nProvide only the revised text, without extra information, starting with the term "
           "”new text:”\n\nOriginal Text:\n{text}"}


NEWS = ("Analyze the news article and determine whether it is ‘Fake’ or ‘Real.’ Label the article using the tag "
        "format: <label>Fake</label> or <label>Real</label>.\nRespond only with the label.\n\nArticle:\n{text}")


SENT = ("Analyze the emotional tone of the text and categorize it as either ‘Positive’, ‘Negative’, or "
        "‘Neutral’. Label the text using the tag format: <label>Positive</label> or <label>Negative</label> or "
        "<label>Neutral</label>. Respond only with the label.\n\nText:\n{text}")


# ---------------------------------------------------------------------------------------------------- data
def data():
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for ds in ("gossipcop", "politifact"):
        pool = []
        for lab, sub in (("Fake", "fake"), ("Real", "real")):
            for f in sorted(glob.glob(str(RAW / f"fnn/x/{ds}_{sub}/*/news_article.json"))):
                t = " ".join(json.load(open(f)).get("text", "").split())
                if len(t.split()) >= 50:
                    pool.append((Path(f).parent.name, " ".join(t.split()[:400]), lab))
        save(ds, pd.DataFrame(pool, columns=["src_id", "text", "label"]), rng)
    s = pd.read_csv(RAW / "sent/train_df.csv").dropna(subset=["text"])
    s = s.assign(text=s.text.str.split().str.join(" "), label=s.sentiment.str.capitalize(), src_id=s.id)
    save("sentiment", s[s.text.str.split().str.len() >= 3][["src_id", "text", "label"]], rng)


def save(ds, pool, rng):
    pool = pool.drop_duplicates("text")
    _, size, test = DATASETS[ds]
    parts = []
    for lab, n in size.items():
        p = pool[pool.label == lab]
        p = p.iloc[rng.permutation(len(p))[:n]].copy()
        p["split"] = ["test"] * test[lab] + ["cal"] * (n - test[lab])
        parts.append(p)
    d = pd.concat(parts).reset_index(drop=True).rename_axis("idx").reset_index()
    d.to_csv(DATA / f"{ds}.csv", index=False)
    print(ds, len(d), d.groupby(["split", "label"]).size().to_dict())


def load(ds):
    return pd.read_csv(DATA / f"{ds}.csv")


# ---------------------------------------------------------------------------------------------- generation
def lm(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"attn_implementation": "eager"} if "gemma-2" in name else {}
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto", **kw).eval()
    except (ValueError, KeyError):                  # Gemma-4 is registered as an image-text-to-text model
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map="auto", **kw).eval()
    return tok, model


def generate(tok, model, jobs, path, temp, max_new, budget):
    """jobs: (key dict, prompt text). Appends {**key, raw} rows; resumes is done by the caller."""
    import torch
    enc = [(k, tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True,
                                       return_dict=False)) for k, p in jobs]
    enc = [(k, e if isinstance(e, list) else e["input_ids"]) for k, e in enc]
    enc.sort(key=lambda j: len(j[1]))
    i, done = 0, 0
    while i < len(enc):
        n = 1
        while i + n < len(enc) and (n + 1) * (len(enc[i + n][1]) + max_new) <= budget and n < 96:
            n += 1
        part = enc[i:i + n]
        L = max(len(e) for _, e in part)
        ids = torch.full((n, L), tok.pad_token_id)
        att = torch.zeros((n, L), dtype=torch.long)
        for r, (_, e) in enumerate(part):
            ids[r, L - len(e):], att[r, L - len(e):] = torch.tensor(e), 1
        with torch.no_grad():
            out = model.generate(input_ids=ids.cuda(), attention_mask=att.cuda(), do_sample=temp > 0, temperature=temp,
                                 top_k=0, top_p=1.0, max_new_tokens=max_new, pad_token_id=tok.pad_token_id)[:, L:].cpu()
        with open(path, "a", encoding="utf-8") as f:
            for r, (k, _) in enumerate(part):
                f.write(json.dumps({**k, "temperature": temp, "raw": tok.decode(out[r], skip_special_tokens=True)}) + "\n")
        i += n
        done += n
        print(f"{path.name} {done}/{len(enc)}", flush=True)


def rows(path, key):
    return {} if not path.exists() else {key(r): r for r in map(json.loads, open(path))}


def mr():
    import torch
    torch.manual_seed(SEED)
    path = DATA_DIR / "text_study_original" / "mr.jsonl"      # first-version rewrites (the paper's: text_mr_b3.py)
    have = rows(path, lambda r: (r["ds"], r["idx"], r["mr"]))
    jobs = [({"ds": ds, "idx": int(i), "mr": m}, MR_PROMPTS[m].format(text=t))
            for ds in DATASETS for i, t in zip(load(ds).idx, load(ds).text) for m in MR_PROMPTS if (ds, int(i), m) not in have]
    tok, model = lm(MR_MODEL)
    generate(tok, model, jobs, path, 0.2, 800, 60000)
    print("mr done", flush=True)


def mr_text(raw):
    m = re.search(r"new text\s*[:\-]", raw, re.I)
    t = raw[m.end():] if m else raw
    return " ".join(t.strip().strip('"“”').split())


def texts(ds):
    d = load(ds).set_index("idx")
    T = {(int(i), "original"): t for i, t in d.text.items()}
    for (ds_, i, m), r in rows(W / "mr.jsonl", lambda r: (r["ds"], r["idx"], r["mr"])).items():
        if ds_ == ds:
            T[(i, m)] = mr_text(r["raw"]) or d.text[i]
    return d, T


def parse(raw, labels):
    """The library's rule (text after <label> or 'label:'), else the only label word mentioned."""
    low = raw.lower()
    for tag in ("<label>", "label:"):
        if tag in low:
            sec = low.split(tag, 1)[1]
            hit = [l for l in labels if l.lower() in sec]
            if hit:
                return min(hit, key=lambda l: sec.index(l.lower()))
    hit = [l for l in labels if re.search(rf"\b{l.lower()}\b", low)]
    return hit[0] if len(hit) == 1 else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["data", "mr"])
    {"data": data, "mr": mr}[ap.parse_args().step]()
