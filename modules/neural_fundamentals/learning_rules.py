"""Classical learning rules.

Two families appear here:

1. Error-correction learning (supervised): the weight change is driven by an
   error = target - output. Perceptron rule and delta (Widrow-Hoff / LMS)
   rule; backpropagation in mlp.py is the multi-layer generalisation.

2. Learning WITHOUT an error signal (unsupervised / energy based):
   * Hebbian: "cells that fire together wire together", dw = eta * y * x.
     Only correlations between pre- and post-synaptic activity matter; there
     is no target. Plain Hebb grows without bound.
   * Oja's rule (modified Hebbian): dw = eta * y * (x - y w). The -y^2 w decay
     term keeps ||w|| -> 1 and w converges to the first principal component
     of the (zero-mean) inputs.
   * Competitive learning: units compete, only the winner (closest prototype)
     learns: dw_win = eta (x - w_win). Result: prototypes move to cluster
     centres (a form of online k-means).
   * Hopfield network: weights set in one shot by a Hebbian outer-product rule;
     recall is a descent on the energy E(s) = -1/2 s^T W s, stored patterns are
     local minima (attractors).
   * Restricted Boltzmann Machine: a stochastic energy model
     E(v, h) = -b.v - c.h - v^T W h, trained with Contrastive Divergence:
     dW ~ <v h>_data - <v h>_reconstruction. It learns to model the input
     distribution, not to match a target label.
"""
import numpy as np

from .neurons import sigmoid
from .tensor_math import cosine_similarity


# --------------------------------------------------------- Hebbian and Oja
def hebbian(X, lr=0.01, epochs=10, seed=0):
    """Plain Hebb: w <- w + lr * y * x with y = w.x. Returns (w, norms per epoch)."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.1, X.shape[1])
    norms = []
    for _ in range(epochs):
        for x in X[rng.permutation(len(X))]:
            y = w @ x
            w = w + lr * y * x
        norms.append(float(np.linalg.norm(w)))
    return w, norms


def oja(X, lr=0.01, epochs=20, seed=0):
    """Oja's rule: w <- w + lr * y * (x - y * w). Returns (w, norms per epoch)."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.1, X.shape[1])
    norms = []
    for _ in range(epochs):
        for x in X[rng.permutation(len(X))]:
            y = w @ x
            w = w + lr * y * (x - y * w)
        norms.append(float(np.linalg.norm(w)))
    return w, norms


def first_principal_component(X):
    """Top right-singular vector of the centred data = PCA direction 1."""
    _, _, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    return Vt[0]


def oja_vs_pca(X, **kw):
    Xc = X - X.mean(axis=0)
    w, norms = oja(Xc, **kw)
    pc1 = first_principal_component(X)
    return {"abs_cosine_oja_pc1": abs(cosine_similarity(w, pc1)),
            "final_norm": norms[-1], "w": w, "pc1": pc1, "norms": norms}


# --------------------------------------------------- competitive learning
def competitive_learning(X, k=3, lr=0.1, epochs=20, seed=0):
    """Winner-take-all: only the nearest prototype moves toward x.
    Learning rate decays linearly to 0 so prototypes settle."""
    rng = np.random.default_rng(seed)
    W = X[rng.choice(len(X), k, replace=False)].copy()   # init on random samples
    steps = epochs * len(X)
    t = 0
    for _ in range(epochs):
        for x in X[rng.permutation(len(X))]:
            win = np.argmin(np.sum((W - x) ** 2, axis=1))
            W[win] += lr * (1 - t / steps) * (x - W[win])
            t += 1
    assign = np.argmin(((X[:, None, :] - W[None]) ** 2).sum(-1), axis=1)
    return W, assign


def cluster_purity(assign, y):
    """Fraction of points whose cluster's majority label equals their own."""
    total = 0
    for c in np.unique(assign):
        total += np.bincount(y[assign == c]).max()
    return total / len(y)


# ------------------------------------------------ error-correction rules
def perceptron(X, t, lr=1.0, epochs=50):
    """Rosenblatt rule, targets t in {0,1}: w <- w + lr * (t - y) * x, y = step(w.x+b).
    Converges in finitely many steps if the data are linearly separable."""
    w = np.zeros(X.shape[1])
    b = 0.0
    errors_per_epoch = []
    for _ in range(epochs):
        errors = 0
        for x, target in zip(X, t):
            y = float(w @ x + b >= 0)
            if y != target:
                w += lr * (target - y) * x
                b += lr * (target - y)
                errors += 1
        errors_per_epoch.append(errors)
        if errors == 0:
            break
    return w, b, errors_per_epoch


def delta_rule(X, t, lr=0.01, epochs=50, seed=0):
    """Widrow-Hoff / LMS (Adaline): linear output y = w.x + b, minimise
    1/2 (t - y)^2 with w <- w + lr * (t - y) * x. Targets t in {-1,+1}."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.01, X.shape[1])
    b = 0.0
    mse = []
    for _ in range(epochs):
        for i in rng.permutation(len(X)):
            err = t[i] - (X[i] @ w + b)
            w += lr * err * X[i]
            b += lr * err
        mse.append(float(np.mean((t - (X @ w + b)) ** 2)))
    return w, b, mse


# ------------------------------------------------------------- Hopfield
class Hopfield:
    """Binary Hopfield network with bipolar states s_i in {-1, +1}."""

    def __init__(self, n):
        self.n = n
        self.W = np.zeros((n, n))

    def store(self, patterns):
        """Hebbian outer-product rule W = 1/n sum_p p p^T with zero diagonal."""
        P = np.asarray(patterns, dtype=np.float64)
        self.W = P.T @ P / self.n
        np.fill_diagonal(self.W, 0)   # no self-connections => energy can't increase

    def energy(self, s):
        return float(-0.5 * s @ self.W @ s)

    def recall(self, s, max_sweeps=20, seed=0):
        """Asynchronous updates (one neuron at a time, random order):
        s_i <- sign(sum_j W_ij s_j); keep s_i if the field is exactly 0.
        Each flip changes E by -|h_i| * 2 <= 0, so energy never increases.
        Returns (final state, energy after every single-neuron update)."""
        rng = np.random.default_rng(seed)
        s = np.array(s, dtype=np.float64)
        energies = [self.energy(s)]
        for _ in range(max_sweeps):
            changed = False
            for i in rng.permutation(self.n):
                h = self.W[i] @ s
                new = s[i] if h == 0 else np.sign(h)
                if new != s[i]:
                    s[i] = new
                    changed = True
                energies.append(self.energy(s))
            if not changed:
                break
        return s, energies


def corrupt(pattern, n_flips, seed=0):
    rng = np.random.default_rng(seed)
    s = np.array(pattern, dtype=np.float64)
    idx = rng.choice(len(s), n_flips, replace=False)
    s[idx] *= -1
    return s


# ------------------------------------------------------------------ RBM
class RBM:
    """Bernoulli-Bernoulli Restricted Boltzmann Machine trained with CD-1."""

    def __init__(self, n_visible, n_hidden, seed=0):
        self.rng = np.random.default_rng(seed)
        self.W = self.rng.normal(0, 0.01, (n_visible, n_hidden))
        self.b = np.zeros(n_visible)   # visible bias
        self.c = np.zeros(n_hidden)    # hidden bias

    def hidden_prob(self, v):
        return sigmoid(v @ self.W + self.c)

    def visible_prob(self, h):
        return sigmoid(h @ self.W.T + self.b)

    def reconstruct(self, v):
        """Deterministic mean-field reconstruction v -> p(h|v) -> p(v|h)."""
        return self.visible_prob(self.hidden_prob(v))

    def cd1_step(self, v0, lr):
        """One Contrastive Divergence (k=1) update on a mini-batch v0:
        positive phase  <v h>_data  uses p(h|v0)
        negative phase  <v h>_model approximated by one Gibbs step v0->h0->v1->h1
        """
        ph0 = self.hidden_prob(v0)
        h0 = (self.rng.random(ph0.shape) < ph0).astype(np.float64)  # sample hidden
        pv1 = self.visible_prob(h0)                                 # reconstruction
        ph1 = self.hidden_prob(pv1)
        n = len(v0)
        self.W += lr * (v0.T @ ph0 - pv1.T @ ph1) / n
        self.b += lr * (v0 - pv1).mean(axis=0)
        self.c += lr * (ph0 - ph1).mean(axis=0)
        return float(np.mean((v0 - pv1) ** 2))

    def fit(self, V, lr=0.1, epochs=200, batch_size=10):
        errs = []
        for _ in range(epochs):
            order = self.rng.permutation(len(V))
            e = [self.cd1_step(V[order[i:i + batch_size]], lr) for i in range(0, len(V), batch_size)]
            errs.append(float(np.mean(e)))
        return errs
