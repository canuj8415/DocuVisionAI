"""Gradient-based optimisers and a training loop.

Every optimiser exposes ``step(params, grad_fn)`` where ``grad_fn(p)`` returns
``(loss, grads)`` evaluated at parameters ``p``. Passing a function (instead
of pre-computed gradients) lets Nesterov evaluate the gradient at its
look-ahead point exactly as in the textbook formula.

Update rules (theta = parameters, eta = learning rate, mu = momentum):
    Gradient descent : theta <- theta - eta * g(theta)
    Momentum         : v <- mu v - eta g(theta);          theta <- theta + v
    Nesterov (NAG)   : v <- mu v - eta g(theta + mu v);   theta <- theta + v
                       (gradient taken at the look-ahead point theta + mu v,
                        so the step "corrects" momentum before it overshoots)

Batch GD vs SGD is decided by the batch size passed to ``train``:
    batch_size=None -> batch gradient descent (all N samples per update)
    batch_size=1    -> pure stochastic gradient descent
    1 < batch_size < N -> mini-batch SGD
"""
import numpy as np


class GradientDescent:
    def __init__(self, lr=0.1):
        self.lr = lr

    def step(self, params, grad_fn):
        loss, g = grad_fn(params)
        for k in params:
            params[k] -= self.lr * g[k]
        return loss


class Momentum:
    def __init__(self, lr=0.1, mu=0.9):
        self.lr, self.mu, self.v = lr, mu, None

    def step(self, params, grad_fn):
        if self.v is None:
            self.v = {k: np.zeros_like(p) for k, p in params.items()}
        loss, g = grad_fn(params)
        for k in params:
            self.v[k] = self.mu * self.v[k] - self.lr * g[k]
            params[k] += self.v[k]
        return loss


class Nesterov:
    """Nesterov Accelerated Gradient (Sutskever et al., 2013 formulation)."""

    def __init__(self, lr=0.1, mu=0.9):
        self.lr, self.mu, self.v = lr, mu, None

    def step(self, params, grad_fn):
        if self.v is None:
            self.v = {k: np.zeros_like(p) for k, p in params.items()}
        lookahead = {k: params[k] + self.mu * self.v[k] for k in params}
        loss, g = grad_fn(lookahead)           # gradient at theta + mu v
        for k in params:
            self.v[k] = self.mu * self.v[k] - self.lr * g[k]
            params[k] += self.v[k]
        return loss


def train(model, X, y, optimizer, epochs=100, batch_size=None, X_val=None, y_val=None,
          seed=0, augment=None):
    """Train ``model`` and return a history dict of per-epoch metrics.

    Recorded losses are the *data* loss (cross-entropy / MSE, no L2 term, no
    dropout) on the full un-augmented training set and on the validation set,
    so curves of differently regularised models are comparable.
    ``augment(X, y, rng) -> (X', y')`` is applied to the training set each epoch.
    """
    rng = np.random.default_rng(seed)
    model.fit_standardizer(X)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for _ in range(epochs):
        Xe, ye = augment(X, y, rng) if augment else (X, y)
        n = len(ye)
        bs = n if batch_size is None else batch_size
        order = rng.permutation(n)
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            xb, yb = Xe[idx], ye[idx]
            optimizer.step(model.params, lambda p: model.loss_and_grads(xb, yb, True, p))
        out, _ = model.forward(X)
        hist["train_loss"].append(model.data_loss(out, y))
        hist["train_acc"].append(float(np.mean(out.argmax(1) == y)))
        if X_val is not None:
            out, _ = model.forward(X_val)
            hist["val_loss"].append(model.data_loss(out, y_val))
            hist["val_acc"].append(float(np.mean(out.argmax(1) == y_val)))
    return hist
