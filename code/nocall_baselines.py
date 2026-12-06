"""SelfCheckGPT (unigram) and out-of-fold Platt / isotonic recalibration (Sec. 5.7, RQ1)."""
import re
from collections import Counter
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from text_cv import REPEATS


TOK = re.compile(r"\w+|[^\w\s]")


def selfcheck_unigram(raws):
    """SelfCheckGPT unigram (max / avg) for the main response raws[0]; returns confidences (higher = more confident)."""
    toks = [TOK.findall(r.lower()) for r in raws]
    cnt = Counter(t for ts in toks for t in ts)
    n, vocab = sum(cnt.values()), len(cnt)
    main = toks[0] or ["<empty>"]
    nll = [-np.log((cnt[t] + 1) / (n + vocab)) for t in main]
    return -np.mean(nll), -np.max(nll)


def recal(splits, s, ok):
    """Out-of-fold Platt (slope >= 0, else base rate) and isotonic, averaged over the repeats."""
    pl, iso = np.zeros(len(s)), np.zeros(len(s))
    for tr, te in splits:
        p = np.full(len(te), ok[tr].mean())
        if 0 < ok[tr].sum() < len(tr):
            lr = LogisticRegression(max_iter=2000).fit(s[tr][:, None], ok[tr])
            if lr.coef_[0, 0] >= 0:
                p = lr.predict_proba(s[te][:, None])[:, 1]
        pl[te] += p / REPEATS
        iso[te] += IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s[tr], ok[tr]).predict(s[te]) / REPEATS
    return pl, iso
