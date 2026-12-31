"""Log-runtime and log-memory regressors, GBRT, regret-weighted classifier, and model I/O."""
from __future__ import annotations

import math
import pickle
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


def _mae(y, pred) -> float:
    return sum(abs(a - b) for a, b in zip(y, pred)) / max(1, len(y))


def _rmse(y, pred) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, pred)) / max(1, len(y)))


def _r2(y, pred) -> float:
    if len(y) < 2:
        return 0.0
    mu = sum(y) / len(y)
    ss_tot = sum((v - mu) ** 2 for v in y)
    ss_res = sum((a - b) ** 2 for a, b in zip(y, pred))
    return 0.0 if ss_tot <= 1e-12 else 1.0 - ss_res / ss_tot


@dataclass
class Score:
    name: str
    target: str
    mae: float
    rmse: float
    r2: float
    rel_mae: float = 0.0


def _rel_mae(y, pred, floor: float = 0.02) -> float:
    pairs = [(a, b) for a, b in zip(y, pred) if a >= floor]
    if not pairs:
        return 0.0
    return sum(abs(a - b) / a for a, b in pairs) / len(pairs)


def score(name: str, target: str, y, pred) -> Score:
    return Score(name, target, _mae(y, pred), _rmse(y, pred), _r2(y, pred), _rel_mae(y, pred))


class _Scaled:
    def __init__(self) -> None:
        self.mean: list[float] = []
        self.std: list[float] = []

    def fit_transform(self, X: list[list[float]]) -> list[list[float]]:
        d = len(X[0])
        self.mean = [sum(row[j] for row in X) / len(X) for j in range(d)]
        self.std = []
        for j in range(d):
            var = sum((row[j] - self.mean[j]) ** 2 for row in X) / len(X)
            self.std.append(math.sqrt(var) or 1.0)
        return self.transform(X)

    def transform(self, X: list[list[float]]) -> list[list[float]]:
        return [[(row[j] - self.mean[j]) / self.std[j] for j in range(len(row))] for row in X]


class MedianBaseline:
    name = "median_baseline"

    def __init__(self) -> None:
        self.value = 1.0

    def fit(self, X, y):
        ordered = sorted(y)
        self.value = ordered[len(ordered) // 2] if ordered else 1.0
        return self

    def predict(self, X) -> list[float]:
        return [self.value] * len(X)


class LinearLog:
    """Least squares on log10(y + eps), predictions converted back to the original unit."""

    name = "linear_regression"

    def __init__(self, eps: float = 1e-3, ridge: float = 0.05) -> None:
        self.eps = eps
        self.ridge = ridge
        self.w = None
        self.scale = _Scaled()

    def fit(self, X, y):
        import numpy as np

        Z = self.scale.fit_transform(X)
        A = np.column_stack([np.ones(len(Z)), np.asarray(Z, dtype=float)])
        target = np.log10(np.asarray(y, dtype=float) + self.eps)
        # Ridge keeps the fit stable when weight features span a wide range.
        if self.ridge > 0:
            reg = np.sqrt(self.ridge) * np.eye(A.shape[1])
            reg[0, 0] = 0.0
            A = np.vstack([A, reg])
            target = np.concatenate([target, np.zeros(reg.shape[0])])
        self.w, *_ = np.linalg.lstsq(A, target, rcond=None)
        return self

    def predict(self, X) -> list[float]:
        import numpy as np

        Z = self.scale.transform(X)
        A = np.column_stack([np.ones(len(Z)), np.asarray(Z, dtype=float)])
        logged = A @ self.w
        # Clamp log-space predictions so size-shift extrapolation cannot overflow.
        return [max(0.0, float(10 ** float(min(6.0, max(-6.0, z)))) - self.eps) for z in logged]

    def coefficients(self) -> list[float]:
        return [float(v) for v in self.w[1:]]


def _variance(y) -> float:
    if len(y) < 2:
        return 0.0
    mu = sum(y) / len(y)
    return sum((v - mu) ** 2 for v in y) / len(y)


def _reg_tree(X, y, depth, max_depth, rng, min_leaf=4):
    if depth >= max_depth or len(y) < min_leaf * 2:
        return ("leaf", sum(y) / len(y) if y else 0.0)
    parent = _variance(y)
    d = len(X[0])
    feats = list(range(d))
    rng.shuffle(feats)
    best = None
    for j in feats[: max(1, int(math.sqrt(d)))]:
        vals = sorted({row[j] for row in X})
        if len(vals) < 2:
            continue
        mids = [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)]
        if len(mids) > 6:
            mids = mids[:: max(1, len(mids) // 6)]
        for t in mids:
            left = [i for i, row in enumerate(X) if row[j] <= t]
            if len(left) < min_leaf or len(X) - len(left) < min_leaf:
                continue
            right = [i for i, row in enumerate(X) if row[j] > t]
            var = (len(left) * _variance([y[i] for i in left]) + len(right) * _variance([y[i] for i in right])) / len(y)
            gain = parent - var
            if best is None or gain > best[0]:
                best = (gain, j, t, left, right)
    if best is None or best[0] <= 1e-8:
        return ("leaf", sum(y) / len(y))
    _, j, t, left, right = best
    return (
        "split",
        j,
        t,
        _reg_tree([X[i] for i in left], [y[i] for i in left], depth + 1, max_depth, rng, min_leaf),
        _reg_tree([X[i] for i in right], [y[i] for i in right], depth + 1, max_depth, rng, min_leaf),
    )


def _pred_reg(node, row) -> float:
    while node[0] == "split":
        _, j, t, left, right = node
        node = left if row[j] <= t else right
    return node[1]


class ForestLog:
    name = "random_forest"

    def __init__(self, trees: int = 8, depth: int = 4, seed: int = 0, eps: float = 1e-3) -> None:
        self.trees_n = trees
        self.depth = depth
        self.seed = seed
        self.eps = eps
        self.nodes = []

    def fit(self, X, y):
        rng = random.Random(self.seed)
        logged = [math.log10(v + self.eps) for v in y]
        self.nodes = []
        n = len(X)
        for _ in range(self.trees_n):
            idx = [rng.randrange(n) for _ in range(n)]
            self.nodes.append(
                _reg_tree([X[i] for i in idx], [logged[i] for i in idx], 0, self.depth, rng)
            )
        return self

    def predict(self, X) -> list[float]:
        out = []
        for row in X:
            z = sum(_pred_reg(node, row) for node in self.nodes) / len(self.nodes)
            out.append(max(0.0, 10 ** z - self.eps))
        return out


def _gini(labels: list[str]) -> float:
    counts = Counter(labels)
    n = len(labels)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


def _majority(labels: list[str]) -> str:
    return Counter(labels).most_common(1)[0][0]


def _cls_tree(X, y, depth, max_depth, rng):
    if depth >= max_depth or len(set(y)) == 1 or len(y) < 6:
        return ("leaf", _majority(y))
    parent = _gini(y)
    d = len(X[0])
    feats = list(range(d))
    rng.shuffle(feats)
    best = None
    for j in feats[: max(1, d)]:
        vals = sorted({row[j] for row in X})
        if len(vals) < 2:
            continue
        mids = [(vals[i] + vals[i + 1]) / 2 for i in range(0, len(vals) - 1, max(1, len(vals) // 5))]
        for t in mids:
            left = [i for i, row in enumerate(X) if row[j] <= t]
            if len(left) < 2 or len(X) - len(left) < 2:
                continue
            right = [i for i, row in enumerate(X) if row[j] > t]
            g = (len(left) * _gini([y[i] for i in left]) + len(right) * _gini([y[i] for i in right])) / len(y)
            gain = parent - g
            if best is None or gain > best[0]:
                best = (gain, j, t, left, right)
    if best is None or best[0] <= 1e-8:
        return ("leaf", _majority(y))
    _, j, t, left, right = best
    return (
        "split",
        j,
        t,
        _cls_tree([X[i] for i in left], [y[i] for i in left], depth + 1, max_depth, rng),
        _cls_tree([X[i] for i in right], [y[i] for i in right], depth + 1, max_depth, rng),
    )


def _pred_cls(node, row) -> str:
    while node[0] == "split":
        _, j, t, left, right = node
        node = left if row[j] <= t else right
    return node[1]


class TreeClassifier:
    name = "decision_tree"

    def __init__(self, depth: int = 4, seed: int = 0) -> None:
        self.depth = depth
        self.seed = seed
        self.node = ("leaf", "dijkstra_heap")

    def fit(self, X, y):
        self.node = _cls_tree(X, y, 0, self.depth, random.Random(self.seed))
        return self

    def predict(self, X) -> list[str]:
        return [_pred_cls(self.node, row) for row in X]


class GradientBoostedLog:
    """Stagewise gradient-boosted regression trees in log10(y + eps) space."""

    name = "gbrt"

    def __init__(self, n_trees: int = 16, depth: int = 3, lr: float = 0.15, seed: int = 0, eps: float = 1e-3) -> None:
        self.n_trees = n_trees
        self.depth = depth
        self.lr = lr
        self.seed = seed
        self.eps = eps
        self.base = 0.0
        self.trees: list = []

    def fit(self, X, y):
        rng = random.Random(self.seed)
        target = [math.log10(max(0.0, v) + self.eps) for v in y]
        self.base = sum(target) / max(1, len(target))
        preds = [self.base] * len(target)
        self.trees = []
        for _ in range(self.n_trees):
            residuals = [t - p for t, p in zip(target, preds)]
            tree = _reg_tree(X, residuals, 0, self.depth, rng, min_leaf=3)
            self.trees.append(tree)
            for i, row in enumerate(X):
                preds[i] += self.lr * _pred_reg(tree, row)
        return self

    def predict(self, X) -> list[float]:
        out: list[float] = []
        for row in X:
            z = self.base + sum(self.lr * _pred_reg(tree, row) for tree in self.trees)
            z = min(6.0, max(-6.0, z))
            out.append(max(0.0, 10 ** z - self.eps))
        return out


def _weighted_gini(labels: list[str], weights: list[float]) -> float:
    totals: dict[str, float] = {}
    w_sum = 0.0
    for lbl, w in zip(labels, weights):
        totals[lbl] = totals.get(lbl, 0.0) + w
        w_sum += w
    if w_sum <= 0:
        return 0.0
    return 1.0 - sum((c / w_sum) ** 2 for c in totals.values())


def _weighted_majority(labels: list[str], weights: list[float]) -> str:
    totals: dict[str, float] = {}
    for lbl, w in zip(labels, weights):
        totals[lbl] = totals.get(lbl, 0.0) + w
    return max(totals, key=totals.get)


def _regret_cls_tree(X, y, w, depth, max_depth):
    if depth >= max_depth or len(set(y)) == 1 or len(y) < 6:
        return ("leaf", _weighted_majority(y, w))
    parent = _weighted_gini(y, w)
    d = len(X[0])
    best = None
    for j in range(d):
        vals = sorted({row[j] for row in X})
        if len(vals) < 2:
            continue
        mids = [(vals[i] + vals[i + 1]) / 2 for i in range(0, len(vals) - 1, max(1, len(vals) // 6))]
        for t in mids:
            left = [i for i, row in enumerate(X) if row[j] <= t]
            if len(left) < 2 or len(X) - len(left) < 2:
                continue
            right = [i for i, row in enumerate(X) if row[j] > t]
            wl = sum(w[i] for i in left)
            wr = sum(w[i] for i in right)
            wt = wl + wr
            if wt <= 0:
                continue
            g = (wl * _weighted_gini([y[i] for i in left], [w[i] for i in left]) + wr * _weighted_gini([y[i] for i in right], [w[i] for i in right])) / wt
            gain = parent - g
            if best is None or gain > best[0]:
                best = (gain, j, t, left, right)
    if best is None or best[0] <= 1e-8:
        return ("leaf", _weighted_majority(y, w))
    _, j, t, left, right = best
    return (
        "split",
        j,
        t,
        _regret_cls_tree([X[i] for i in left], [y[i] for i in left], [w[i] for i in left], depth + 1, max_depth),
        _regret_cls_tree([X[i] for i in right], [y[i] for i in right], [w[i] for i in right], depth + 1, max_depth),
    )


class RegretClassifier:
    """Cost/regret-weighted decision tree prioritizing high-regret instances."""

    name = "regret_tree"

    def __init__(self, depth: int = 4) -> None:
        self.depth = depth
        self.node = ("leaf", "dijkstra_heap")

    def fit(self, X, y, sample_weights: list[float] | None = None):
        w = sample_weights if sample_weights is not None else [1.0] * len(y)
        self.node = _regret_cls_tree(X, y, w, 0, self.depth)
        return self

    def predict(self, X) -> list[str]:
        return [_pred_cls(self.node, row) for row in X]


def _ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    out = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[indexed[k][0]] = avg_rank
        i = j + 1
    return out


def spearman_corr(y_true: list[float], y_pred: list[float]) -> float:
    """Spearman rank correlation between actual and predicted values."""
    if len(y_true) < 2:
        return 0.0
    rx = _ranks(y_true)
    ry = _ranks(y_pred)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 1e-12 else 0.0


def save_bundle(bundle: dict, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as fh:
        pickle.dump(bundle, fh)
    return target


def load_bundle(path: str | Path) -> dict:
    with Path(path).open("rb") as fh:
        return pickle.load(fh)


def classification_report(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    """Accuracy and macro F1 for the fastest-algorithm label."""
    labels = sorted(set(y_true) | set(y_pred))
    correct = sum(a == b for a, b in zip(y_true, y_pred))
    f1s = []
    for label in labels:
        tp = sum(a == label and b == label for a, b in zip(y_true, y_pred))
        fp = sum(a != label and b == label for a, b in zip(y_true, y_pred))
        fn = sum(a == label and b != label for a, b in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    precisions = []
    recalls = []
    confusion: dict[str, dict[str, int]] = {a: {b: 0 for b in labels} for a in labels}
    for truth, pred in zip(y_true, y_pred):
        confusion[truth][pred] += 1
    for label in labels:
        tp = sum(a == label and b == label for a, b in zip(y_true, y_pred))
        fp = sum(a != label and b == label for a, b in zip(y_true, y_pred))
        fn = sum(a == label and b != label for a, b in zip(y_true, y_pred))
        precisions.append(tp / (tp + fp) if tp + fp else 0.0)
        recalls.append(tp / (tp + fn) if tp + fn else 0.0)
    return {
        "accuracy": correct / max(1, len(y_true)),
        "macro_f1": sum(f1s) / max(1, len(f1s)),
        "macro_precision": sum(precisions) / max(1, len(precisions)),
        "macro_recall": sum(recalls) / max(1, len(recalls)),
        "graphs": float(len(y_true)),
        "confusion": confusion,
    }


def sign_test(wins: int, losses: int) -> float:
    """Two-sided sign-test p-value. Ties are dropped before the call."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    # Sum Binomial(n, 0.5) tails.
    total = 0.0
    for i in range(0, k + 1):
        total += _binom_pmf(n, i)
    return min(1.0, 2.0 * total)


def _binom_pmf(n: int, k: int) -> float:
    # n is small in this study, so the exact product is stable.
    coeff = 1.0
    for i in range(1, k + 1):
        coeff *= (n - k + i) / i
    return coeff / (2 ** n)


def loglog_slope(sizes: list[float], times: list[float]) -> float:
    pts = [(math.log(n), math.log(t)) for n, t in zip(sizes, times) if n > 1 and t > 0]
    if len(pts) < 2:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    num = sum((x - mx) * (y - my) for x, y in pts)
    den = sum((x - mx) ** 2 for x, _y in pts)
    return num / den if den else 0.0
