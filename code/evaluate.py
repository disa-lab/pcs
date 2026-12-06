"""Shared definitions: version names, AUROC, and the constrained least-squares weight fits of Eq. 3 (fit_single) and Eq. 5 (fit_joint)."""
from __future__ import annotations
from pathlib import Path

from config import DATA, RESULTS
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata


ROOT = DATA                                  # code sets live in data/metamorphic_data_*




VERSIONS = ["original", "rename_variables", "swap_if_else", "dead_code_insertion", "comment_insertion",
            "add_braces", "flip_comparisons", "explicit_conditions", "all"]


RIDGE = 1e-4            # pull towards equal weights (relative to a mean squared error of ~0.25)


N_STARTS = 20           # starting points for the joint (bilinear) fit


SEED = 42


def split_file(dedup: int | None = None, splits: str = "dedup") -> Path:
    """The full split (split.csv) or one deduplicated split of make_dedup.py (folder `splits`)."""
    return DATA / ("split.csv" if dedup is None else f"{splits}/split_s{dedup:02d}.csv")


def simplex_ls(F: np.ndarray, y: np.ndarray) -> np.ndarray:
    """argmin_w mean((F w - y)^2) + RIDGE * |w - 1/k|^2   s.t. w >= 0, sum(w) = 1."""
    k = F.shape[1]
    A, b = F.T @ F / len(y), F.T @ y / len(y)
    u = np.full(k, 1 / k)
    res = minimize(lambda w: w @ A @ w - 2 * b @ w + RIDGE * ((w - u) ** 2).sum(),
                   u, jac=lambda w: 2 * (A @ w - b) + 2 * RIDGE * (w - u),
                   bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def fit_single(X1: np.ndarray, y: np.ndarray) -> np.ndarray:
    """MR weights of one model (Eq. 1). X1: functions x versions."""
    return simplex_ls(X1, y)


def joint_loss(X, y, w, a):
    s = np.einsum("nlm,l,m->n", X, a, w)
    L, M = X.shape[1:]
    return ((s - y) ** 2).mean() + RIDGE * (((w - 1 / M) ** 2).sum() + ((a - 1 / L) ** 2).sum())


def fit_joint(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shared MR weights w and model weights a (Eq. 1 + Eq. 2), alternating exact solves from several
    starting points (the first is equal weights); the best fit is kept."""
    L, M = X.shape[1:]
    rng = np.random.default_rng(SEED)
    starts = [np.full(L, 1 / L)] + [rng.dirichlet(np.ones(L)) for _ in range(N_STARTS - 1)]
    best = None
    for a in starts:
        prev = np.inf
        for _ in range(200):
            w = simplex_ls(np.einsum("nlm,l->nm", X, a), y)
            a = simplex_ls(np.einsum("nlm,m->nl", X, w), y)
            loss = joint_loss(X, y, w, a)
            if prev - loss < 1e-12:
                break
            prev = loss
        if best is None or loss < best[0] - 1e-12:
            best = (loss, w, a)
    return best[1], best[2]


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC; ties count one half."""
    r = rankdata(s)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
