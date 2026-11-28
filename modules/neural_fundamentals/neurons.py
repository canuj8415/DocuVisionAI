"""Single neurons and activation functions.

* McCulloch-Pitts (1943) neuron: binary inputs, fixed (not learned) weights,
  output 1 iff the weighted sum reaches a threshold theta.
* Sigmoid neuron: y = sigma(w.x + b), differentiable => trainable by
  gradient descent.
* Activations step / sigmoid / tanh / relu and their derivatives.
"""
import itertools

import numpy as np


# ------------------------------------------------------------- activations
def step(z):
    return (z >= 0).astype(np.float64)


def d_step(z):
    # derivative is 0 everywhere (undefined at 0) => backprop gets no signal
    return np.zeros_like(z, dtype=np.float64)


def sigmoid(z):
    # numerically stable form: avoid exp overflow for large |z|
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def d_sigmoid(z):
    s = sigmoid(z)
    return s * (1 - s)               # max 0.25 at z = 0


def tanh(z):
    return np.tanh(z)


def d_tanh(z):
    return 1 - np.tanh(z) ** 2       # max 1 at z = 0, zero-centred output


def relu(z):
    return np.maximum(z, 0)


def d_relu(z):
    return (z > 0).astype(np.float64)


ACTIVATIONS = {
    "step": (step, d_step),
    "sigmoid": (sigmoid, d_sigmoid),
    "tanh": (tanh, d_tanh),
    "relu": (relu, d_relu),
}


def plot_activations(path):
    """Save a 2-panel figure: activation shapes (left) and derivatives (right)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.linspace(-5, 5, 1001)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in ["step", "sigmoid", "tanh"]:
        f, df = ACTIVATIONS[name]
        axes[0].plot(z, f(z), label=name)
        axes[1].plot(z, df(z), label=f"d {name}/dz")
    axes[0].set_title("Activation functions")
    axes[1].set_title("Derivatives (step: 0 almost everywhere)")
    for ax in axes:
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.set_xlabel("z")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------- McCulloch-Pitts neuron
class MPNeuron:
    """y = 1 if sum_i w_i x_i >= theta else 0. Weights are +1 (excitatory) or
    -1 (inhibitory) and are set by hand - there is no learning."""

    def __init__(self, weights, threshold):
        self.w = np.asarray(weights, dtype=np.float64)
        self.theta = threshold

    def __call__(self, x):
        return int(np.dot(self.w, x) >= self.theta)

    def truth_table(self):
        n = len(self.w)
        return [(bits, self(np.array(bits))) for bits in itertools.product([0, 1], repeat=n)]


def mp_and():
    return MPNeuron([1, 1], threshold=2)   # fires only when both inputs are on


def mp_or():
    return MPNeuron([1, 1], threshold=1)   # fires when at least one input is on


def mp_not():
    return MPNeuron([-1], threshold=0)     # inhibitory input: 0 -> 1, 1 -> 0


def mp_xor_search(values=(-2, -1, 0, 1, 2), thresholds=np.arange(-3, 3.5, 0.5)):
    """Exhaustively try every weight pair and threshold on a grid and count how
    many single MP neurons reproduce XOR. The answer is 0: XOR is not linearly
    separable, so no single threshold unit (any real w, theta) can compute it."""
    target = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}
    tried, found = 0, 0
    for w1 in values:
        for w2 in values:
            for t in thresholds:
                tried += 1
                n = MPNeuron([w1, w2], t)
                if all(n(np.array(k)) == v for k, v in target.items()):
                    found += 1
    return {"configurations_tried": tried, "xor_solutions_found": found}


# ----------------------------------------------------------- sigmoid neuron
class SigmoidNeuron:
    """y = sigmoid(w.x + b), trained by gradient descent on binary cross-entropy.
    For BCE the gradient simplifies to dL/dz = y - t."""

    def __init__(self, n_inputs, seed=0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.1, n_inputs)
        self.b = 0.0

    def forward(self, X):
        return sigmoid(X @ self.w + self.b)

    def fit(self, X, t, lr=1.0, epochs=2000):
        losses = []
        for _ in range(epochs):
            y = self.forward(X)
            losses.append(float(-np.mean(t * np.log(y + 1e-12) + (1 - t) * np.log(1 - y + 1e-12))))
            dz = (y - t) / len(t)
            self.w -= lr * X.T @ dz
            self.b -= lr * dz.sum()
        return losses
