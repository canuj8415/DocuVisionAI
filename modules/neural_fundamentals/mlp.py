"""A multilayer feed-forward network (MLP) implemented from scratch with NumPy.

Forward pass for layer l = 1..L (a0 = x, row-vector convention, mini-batch X):
    Z_l = A_{l-1} W_l + b_l
    A_l = g(Z_l)                    (hidden layers; g = sigmoid / tanh / relu)
    output: softmax(Z_L) for classification, or identity for regression/MSE.

Losses (N = batch size, Y = one-hot targets):
    softmax cross-entropy  L = -1/N sum_n log p_{n, y_n}
    mean squared error     L = 1/(2N) sum_n ||out_n - Y_n||^2
    L2 regularisation adds  lambda/2 * sum_l ||W_l||_F^2   (biases not decayed)

Backpropagation (chain rule, delta_l = dL/dZ_l):
    delta_L = (P - Y) / N            (softmax + CE, and also identity + MSE)
    dL/dW_l = A_{l-1}^T delta_l + lambda W_l
    dL/db_l = sum over rows of delta_l
    delta_{l-1} = (delta_l W_l^T) * g'(Z_{l-1})    (* = element-wise; times the
                                                    dropout mask if used)

Parameters (learned): every W_l and b_l.
Hyperparameters (chosen by us): layer sizes, activation, initialisation,
L2 strength, dropout rate, standardisation, and (in optimizers.py) the
learning rate, momentum, batch size and number of epochs.
"""
import numpy as np

from .neurons import ACTIVATIONS
from .tensor_math import numerical_gradient, relative_error


def init_weights(method, fan_in, fan_out, rng):
    """Weight initialisation schemes.
    zeros  : all 0 -> every hidden unit computes the same thing (symmetry is never broken)
    small  : N(0, 0.01^2) -> signals shrink layer by layer in deep nets (vanishing)
    xavier : N(0, 2/(fan_in+fan_out)) (Glorot) keeps variance ~constant for tanh/sigmoid
    he     : N(0, 2/fan_in) compensates for ReLU zeroing half of its inputs
    """
    if method == "zeros":
        return np.zeros((fan_in, fan_out))
    if method == "small":
        return rng.normal(0, 0.01, (fan_in, fan_out))
    if method == "xavier":
        return rng.normal(0, np.sqrt(2.0 / (fan_in + fan_out)), (fan_in, fan_out))
    if method == "he":
        return rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))
    raise ValueError(f"unknown init {method!r}")


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)  # subtract row max: same result, no overflow
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def one_hot(y, k):
    Y = np.zeros((len(y), k))
    Y[np.arange(len(y)), y] = 1
    return Y


class MLP:
    def __init__(self, layer_sizes, activation="tanh", loss="ce", init="xavier",
                 l2=0.0, dropout=0.0, standardize=False, seed=0):
        """layer_sizes e.g. [2, 16, 2]; loss 'ce' (softmax output) or 'mse'
        (identity output vs one-hot targets); dropout = probability of
        dropping a hidden unit during training (inverted dropout)."""
        self.layer_sizes = list(layer_sizes)
        self.activation = activation
        self.loss_name = loss
        self.init = init
        self.l2 = l2
        self.dropout = dropout
        self.standardize = standardize
        self.seed = seed
        self.g, self.dg = ACTIVATIONS[activation]
        rng = np.random.default_rng(seed)
        self.params = {}
        for l, (fi, fo) in enumerate(zip(self.layer_sizes[:-1], self.layer_sizes[1:]), start=1):
            self.params[f"W{l}"] = init_weights(init, fi, fo, rng)
            self.params[f"b{l}"] = np.zeros(fo)
        self.L = len(self.layer_sizes) - 1
        self.dropout_rng = np.random.default_rng(seed + 1000)
        self.mu = None
        self.sigma = None

    # ---------------------------------------------------- bookkeeping
    def num_parameters(self):
        return int(sum(p.size for p in self.params.values()))

    def hyperparameters(self):
        return {"layer_sizes": self.layer_sizes, "activation": self.activation,
                "loss": self.loss_name, "init": self.init, "l2": self.l2,
                "dropout": self.dropout, "standardize": self.standardize, "seed": self.seed}

    # ---------------------------------------------- input standardisation
    def fit_standardizer(self, X):
        """Learn per-feature mean/std on the TRAINING set only (never on val/test)."""
        if self.standardize:
            self.mu = X.mean(axis=0)
            self.sigma = X.std(axis=0) + 1e-8

    def _prep(self, X):
        return X if self.mu is None else (X - self.mu) / self.sigma

    # ------------------------------------------------------- forward pass
    def forward(self, X, train=False, params=None):
        p = self.params if params is None else params
        A = self._prep(X)
        cache = {"A0": A}
        for l in range(1, self.L + 1):
            Z = A @ p[f"W{l}"] + p[f"b{l}"]       # broadcasting adds b to every row
            cache[f"Z{l}"] = Z
            if l < self.L:
                A = self.g(Z)
                if train and self.dropout > 0:
                    # inverted dropout: scale kept units by 1/(1-p) so no rescaling at test time
                    mask = (self.dropout_rng.random(A.shape) >= self.dropout) / (1 - self.dropout)
                    A = A * mask
                    cache[f"M{l}"] = mask
            else:
                A = softmax(Z) if self.loss_name == "ce" else Z
            cache[f"A{l}"] = A
        return A, cache

    def _targets(self, y, out):
        return one_hot(y, out.shape[1]) if y.ndim == 1 else y

    def data_loss(self, out, y):
        Y = self._targets(y, out)
        if self.loss_name == "ce":
            return float(-np.mean(np.sum(Y * np.log(out + 1e-12), axis=1)))
        return float(0.5 * np.mean(np.sum((out - Y) ** 2, axis=1)))

    def loss(self, X, y, train=False, params=None):
        """Total objective = data loss + L2 penalty. Returns (loss, out, cache)."""
        p = self.params if params is None else params
        out, cache = self.forward(X, train, p)
        reg = 0.5 * self.l2 * sum(np.sum(p[f"W{l}"] ** 2) for l in range(1, self.L + 1))
        return self.data_loss(out, y) + reg, out, cache

    # ---------------------------------------------------- backpropagation
    def backward(self, cache, y, params=None):
        p = self.params if params is None else params
        out = cache[f"A{self.L}"]
        Y = self._targets(y, out)
        N = out.shape[0]
        delta = (out - Y) / N   # dL/dZ_L for softmax+CE and for identity+MSE
        grads = {}
        for l in range(self.L, 0, -1):
            grads[f"W{l}"] = cache[f"A{l-1}"].T @ delta + self.l2 * p[f"W{l}"]
            grads[f"b{l}"] = delta.sum(axis=0)
            if l > 1:
                dA = delta @ p[f"W{l}"].T
                if f"M{l-1}" in cache:
                    dA = dA * cache[f"M{l-1}"]
                delta = dA * self.dg(cache[f"Z{l-1}"])
        return grads

    def loss_and_grads(self, X, y, train=True, params=None):
        loss, _, cache = self.loss(X, y, train, params)
        return loss, self.backward(cache, y, params)

    # -------------------------------------------------------- prediction
    def predict(self, X):
        out, _ = self.forward(X)
        return out.argmax(axis=1)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == y))


def check_model_gradients(model, X, y, eps=1e-5):
    """Compare backprop gradients with central differences for every parameter.
    Requires dropout == 0 (the loss must be deterministic). Returns {name: rel_error}."""
    assert model.dropout == 0, "disable dropout for gradient checking"
    _, analytic = model.loss_and_grads(X, y, train=False)
    errors = {}
    for name, P in model.params.items():
        numeric = numerical_gradient(lambda: model.loss(X, y)[0], P, eps)
        errors[name] = relative_error(analytic[name], numeric)
    return errors
