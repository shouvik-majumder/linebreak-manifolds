"""Linear probes for character count, line width, and characters remaining.

    ridge_cv        ridge regression from activations to a scalar target, scored by held-out R^2
                    and RMSE under cross-validation grouped by document (specification, C1)
    ols_in_sample   ordinary least squares fit and scored on the same tokens, the probe of the
                    replication (`fit_linear_regression_chars_since_nl`), kept for comparison
    onevsrest       one logistic probe per count value, each a binary classifier of that value
                    against all other values (paper section 2.4, A8)

All probes use numpy or torch on the CPU. Activations are centred, and the intercept is fitted
separately.
"""
from __future__ import annotations

import numpy as np
import torch


def group_folds(groups: np.ndarray, n_folds: int, seed: int = 0) -> np.ndarray:
    """Fold index of each sample, with all samples of a group in the same fold."""
    u = np.unique(groups)
    perm = np.random.default_rng(seed).permutation(len(u))
    fold_of = dict(zip(u[perm], np.arange(len(u)) % n_folds))
    return np.array([fold_of[g] for g in groups])


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Ridge weights and intercept. The penalty is alpha times the identity on centred inputs.

    The solve uses the d x d normal equations when n >= d and the n x n dual form otherwise.
    """
    mx, my = X.mean(0), y.mean()
    Xc, yc = X - mx, y - my
    n, d = Xc.shape
    if n >= d:
        w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ yc)
    else:
        w = Xc.T @ np.linalg.solve(Xc @ Xc.T + alpha * np.eye(n), yc)
    return w, float(my - mx @ w)


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(1.0 - np.sum((y - yhat) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))


def ridge_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas: list[float],
             n_folds: int = 5, seed: int = 0) -> dict:
    """Held-out R^2 and RMSE of ridge probes, grouped cross-validation by document.

    The penalty is chosen by the pooled held-out R^2 over the outer folds, which makes the
    reported R^2 slightly optimistic. Nested cross-validation is not used because the number of
    penalties is small (6) [choice of this implementation].
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    folds = group_folds(groups, n_folds, seed)
    best = None
    for a in alphas:
        pred = np.empty_like(y)
        for f in range(n_folds):
            tr, te = folds != f, folds == f
            w, b = ridge_fit(X[tr], y[tr], a)
            pred[te] = X[te] @ w + b
        r2 = r2_score(y, pred)
        if best is None or r2 > best["r2"]:
            best = {"alpha": a, "r2": r2, "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
                    "pred": pred}
    w, b = ridge_fit(X, y, best["alpha"])
    best.update(weights=w, intercept=b)
    return best


def ols_in_sample(X: np.ndarray, y: np.ndarray) -> dict:
    """In-sample R^2 of an unregularised least-squares fit (the replication's measure)."""
    X = np.asarray(X, dtype=np.float64)
    A = np.c_[X, np.ones(len(X))]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    return {"r2": r2_score(y, pred), "rmse": float(np.sqrt(np.mean((y - pred) ** 2)))}


def onevsrest(X: np.ndarray, y: np.ndarray, classes: np.ndarray, l2: float = 1e-3,
              steps: int = 500, lr: float = 0.05, seed: int = 0) -> dict:
    """One-vs-rest logistic probes, one per class value (paper section 2.4).

    Every class has its own sigmoid output and binary cross-entropy loss, as in the paper's 150
    one-vs-rest probes. Training uses full-batch Adam on standardised inputs. The returned weights
    are mapped back to the unstandardised activation space. Prediction is the class with the
    largest logit.

    Returns weights [n_classes, d], biases [n_classes], and a predict function.
    """
    torch.manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    Z = (Xt - mu) / sd
    cl = torch.as_tensor(classes)
    Y = (torch.as_tensor(y)[:, None] == cl[None, :]).float()
    W = torch.zeros((len(classes), X.shape[1]), requires_grad=True)
    b = torch.zeros(len(classes), requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    # Positive examples of one class are about 1/n_classes of the data, so each class loss is
    # reweighted to give positives and negatives equal total weight.
    pos = Y.sum(0).clamp(min=1.0)
    pw = (len(Y) - pos) / pos
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ W.T + b, Y, pos_weight=pw)
        (loss + l2 * (W ** 2).sum()).backward()
        opt.step()
    Wr = (W / sd).detach().numpy()
    br = (b - (W * mu / sd).sum(1)).detach().numpy()

    def predict(Xn: np.ndarray) -> np.ndarray:
        return np.asarray(classes)[np.argmax(Xn @ Wr.T + br, axis=1)]

    return {"weights": Wr, "biases": br, "predict": predict}


def probe_rmse(predict, X: np.ndarray, y: np.ndarray) -> float:
    """RMSE in characters of the predicted class against the true count."""
    return float(np.sqrt(np.mean((predict(X) - y) ** 2)))
