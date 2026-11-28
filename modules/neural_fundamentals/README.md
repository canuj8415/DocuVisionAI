# Neural Network Fundamentals (from scratch, NumPy only)

Educational module of DocuVision AI. It is **independent of the main app**: it
uses only Python, NumPy and matplotlib, no autograd library. Every gradient is
derived by hand and verified numerically. All data are synthetic and generated
with fixed seeds, so every reported number is reproducible.

## Run

From the project root:

```bat
venv\Scripts\python -m modules.neural_fundamentals.experiments    :: all experiments
venv\Scripts\python -m pytest tests/test_fundamentals.py -q         :: unit tests
```

The experiments write to `outputs/fundamentals/`: PNG plots, `results.json`
(every measured value) and `results.md` (tables). **The numbers quoted in
reports must be copied from `results.md` — they are measured, not invented.**

## Files

| File | What it contains |
|---|---|
| `datasets.py` | seeded synthetic data: XOR, two moons, Gaussian blobs, 5x5 letter glyphs (T, L, X), 8x8 "document layout" glyphs (text / table / figure) |
| `tensor_math.py` | tensor creation and rank, broadcasting (checked against loops), matmul (checked against the triple loop), inner product, reshape round-trip, SVD low-rank approximation of a synthetic document image, central-difference gradients and relative error |
| `neurons.py` | McCulloch-Pitts neuron (AND / OR / NOT; exhaustive search showing no single unit computes XOR), sigmoid neuron, step / sigmoid / tanh / ReLU + derivatives, activation plot |
| `mlp.py` | `MLP` class: forward pass, softmax cross-entropy and MSE losses, backpropagation, initialisations (zeros, small random, Xavier, He), L2, inverted dropout, input standardisation, `num_parameters()` and `hyperparameters()`, `check_model_gradients()` |
| `optimizers.py` | `GradientDescent` (batch GD / mini-batch SGD / stochastic GD depending on batch size), `Momentum`, `Nesterov`; `train()` loop with optional per-epoch augmentation |
| `learning_rules.py` | Hebbian, Oja, competitive (winner-take-all), perceptron, delta (LMS) rules; Hopfield network; RBM trained with CD-1 |
| `experiments.py` | runs everything and writes the outputs |

Parameters vs hyperparameters: parameters are the learned `W_l, b_l`
(`MLP.num_parameters()`); hyperparameters are chosen by us before training —
layer sizes, activation, initialisation, L2, dropout, standardisation
(`MLP.hyperparameters()`) and learning rate, momentum, batch size, epochs
(arguments of the optimiser / `train`).

## Maths cheat-sheet (for the viva)

### Forward pass (row-vector convention, mini-batch X of N rows)

    Z_l = A_{l-1} W_l + b_l          (b_l broadcast to every row), A_0 = X
    A_l = g(Z_l)                     hidden layers, g in {sigmoid, tanh, relu}
    P   = softmax(Z_L),  P_nk = exp(Z_nk) / sum_j exp(Z_nj)

Activations: sigma(z) = 1/(1+e^-z), sigma' = sigma(1-sigma) <= 0.25;
tanh' = 1 - tanh^2 <= 1; step' = 0 (so no gradient flows through a step unit).

### Losses

    cross-entropy  L = -(1/N) sum_n log P_{n,y_n}
    MSE            L = (1/2N) sum_n ||A_L,n - Y_n||^2
    L2 penalty     + (lambda/2) sum_l ||W_l||^2

### Backpropagation (chain rule), delta_l = dL/dZ_l

    delta_L     = (P - Y) / N                         (softmax+CE; also identity+MSE)
    dL/dW_l     = A_{l-1}^T delta_l + lambda W_l
    dL/db_l     = sum_n delta_l[n, :]
    delta_{l-1} = (delta_l W_l^T) ⊙ g'(Z_{l-1})       (⊙ dropout mask if used)

Inverted dropout: during training A <- A ⊙ m / (1-p), m ~ Bernoulli(1-p); at
test time nothing changes. Standardisation: x <- (x - mu_train) / sigma_train.

### Gradient check

    numeric_i = (L(theta + eps e_i) - L(theta - eps e_i)) / (2 eps),  eps = 1e-5
    rel_error = ||g_analytic - g_numeric|| / (||g_analytic|| + ||g_numeric||)

In float64 a correct implementation gives about 1e-9 or lower; the tests require < 1e-5.

### Optimisers (eta = learning rate, mu = momentum)

    Batch GD      theta <- theta - eta * grad L(theta) on all N samples
    SGD           same, but the gradient uses a mini-batch (or one sample)
    Momentum      v <- mu v - eta grad L(theta);           theta <- theta + v
    Nesterov      v <- mu v - eta grad L(theta + mu v);    theta <- theta + v

Nesterov evaluates the gradient at the look-ahead point where momentum is about
to carry the parameters, which damps overshooting. The code passes a gradient
*function* to `step()` so this is implemented literally.

### Initialisation

    zeros   W = 0                   all hidden units identical forever (symmetry)
    small   W ~ N(0, 0.01^2)        activations/gradients shrink in deep nets
    Xavier  W ~ N(0, 2/(n_in+n_out)) keeps variance for tanh/sigmoid
    He      W ~ N(0, 2/n_in)         keeps variance for ReLU

### SVD

A = U S V^T. Keeping the k largest singular values gives the best rank-k
approximation A_k (Eckart-Young), with ||A - A_k||_F = sqrt(sum_{i>k} s_i^2).
Storing A_k needs k(m+n+1) numbers instead of mn.

### Learning rules

    Hebbian        dw = eta y x,           y = w.x       (no target; ||w|| grows without bound)
    Oja            dw = eta y (x - y w)                  (||w|| -> 1, w -> first principal component)
    Competitive    winner c = argmin_j ||x - w_j||;  dw_c = eta (x - w_c)   (only the winner learns)
    Perceptron     dw = eta (t - y) x,     y = step(w.x + b)
    Delta / LMS    dw = eta (t - w.x - b) x                     (gradient descent on squared error)

Difference from error-correction learning: perceptron, delta rule and
backpropagation change weights in proportion to an *error* (target minus
output), so they need labels. Hebbian, Oja and competitive learning use only
the correlations / similarities in the inputs (unsupervised). Hopfield and RBM
are *energy-based*: learning shapes an energy landscape so that the data sit in
low-energy states, and inference is a descent in that energy.

### Hopfield network

Bipolar states s in {-1,+1}^n. Storage (Hebbian outer product):
W = (1/n) sum_p p p^T with W_ii = 0. Recall with asynchronous updates
s_i <- sign(sum_j W_ij s_j). Energy E(s) = -1/2 s^T W s. Because W is symmetric
with zero diagonal, each flip changes E by -2|h_i| <= 0, so E never increases
and the state settles in a local minimum (ideally the stored pattern).
Capacity is roughly 0.14 n random patterns (here n = 25, 3 patterns).

### Restricted Boltzmann Machine and CD-1

Energy E(v,h) = -b.v - c.h - v^T W h; p(h_j=1|v) = sigma(c_j + v.W_:j),
p(v_i=1|h) = sigma(b_i + W_i:.h). Contrastive Divergence with one Gibbs step:

    h0 ~ p(h|v0);  v1 = p(v|h0);  h1 = p(h|v1)
    dW = eta ( v0^T p(h|v0) - v1^T h1 ) / N
    db = eta mean(v0 - v1);   dc = eta mean(p(h|v0) - h1)

## Honest limitations

- Datasets are tiny and synthetic; results show the *concepts*, not
  state-of-the-art performance, and are not evidence about real documents.
- The "document glyph" task is a toy 8x8 problem, not the DocuVision layout model.
- Only input standardisation is implemented (no batch normalisation layer).
- In the measured regularisation/augmentation runs, L2, dropout and jitter
  mainly cut the validation *loss* (the unregularised net becomes over-confident).
  They do not raise final validation *accuracy* on this tiny task, and strong
  L2 / dropout lower it. Report that as it is.
- Single seeds are used for comparisons; differences of a few tenths of a
  percent between configurations are within seed-to-seed noise.
