"""Text classification data (Sec. 5.4): datasets, rewrites M1-M3, label parser.

    python code/text_study.py data    # sample Gossipcop, Politifact, Sentiment (needs the raw datasets in data/text_study/raw)
        ->  data/text_study/data/<dataset>.csv  (included, so this step is optional)

The M1-M3 rewrites (data/text_study/mr.jsonl) are made by text_mr.py.

The API models' labels and baselines on these texts are collected by api_baselines.py (labels_<model>.jsonl and
base_<model>.jsonl). Articles are cut to their first 400 words so that a rewrite fits the output limit.
Raw sources: FakeNewsNet (gossipcop / politifact news_article.json files under raw/fnn/x/) and the
Multiclass-Sentiment-Analysis training file (raw/sent/train_df.csv).
"""
import argparse
import glob
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

from config import DATA as DATA_DIR


W = DATA_DIR / "text_study"


RAW, DATA = W / "raw", W / "data"


SEED = 20261122


DATASETS = {"gossipcop": ("Gossipcop", {"Real": 198, "Fake": 195}, {"Real": 39, "Fake": 39}),
            "politifact": ("Politifact", {"Real": 66, "Fake": 69}, {"Real": 13, "Fake": 13}),
            "sentiment": ("Sentiment", {"Positive": 135, "Negative": 135, "Neutral": 135},
                          {"Positive": 26, "Negative": 26, "Neutral": 26})}


VERS = ["original", "mr1", "mr2", "mr3"]


N_SC = 3          # extra samples of the original -> 4 queries, same as PCS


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
def rows(path, key):
    return {} if not path.exists() else {key(r): r for r in map(json.loads, open(path))}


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
    ap.add_argument("step", choices=["data"])
    {"data": data}[ap.parse_args().step]()
