# Java baseline (neural network fundamentals)

**What this is:** a small, dependency-free Java 17+ re-implementation of the core
ideas of `modules/neural_fundamentals` (tensor operations, a one-hidden-layer MLP,
backpropagation, SGD / Momentum / Nesterov, numerical gradient check). It exists to
partially address the course compendium's request for C/C++/Java fundamentals.

**What this is not:** DocuVision AI itself is written in Python. This folder is
*not* a Java or C++ port of the project (no OCR, layout analysis, VAE, UI, export).
It is a baseline showing the same maths in a compiled language.

## Files (`src/main/java/docuvision/`)

| File | Contents |
|---|---|
| `Matrix.java` | row-major dense matrix: creation (`of`, `randn` with seed), broadcasting row-vector add (bias), `matmul`, `transpose`, inner (Frobenius/dot) product, `reshape`, element-wise ops |
| `MLP.java` | 1 hidden layer (sigmoid or tanh), softmax + cross-entropy, Xavier init, backprop |
| `Optimizers.java` | `SGD`, `Momentum`, Nesterov (`Momentum(lr, mu, true)`, gradient at look-ahead `theta + mu v`) |
| `GradientCheck.java` | central differences vs backprop, max relative error |
| `Main.java` | demo (gradient check, XOR, 3-class Gaussian blobs with each optimiser and activation) and `test` mode |

## Build and run (Windows, JDK 17+ on PATH)

```bat
cd java_baseline
build.bat          :: compile to out\ and run the demo
build.bat test     :: self-tests; exit code 0 = all passed, 1 = failure
```

Manually: `javac -d out src\main\java\docuvision\*.java` then `java -cp out docuvision.Main [test]`.

`pom.xml` (Maven, `release 17`, no dependencies) is included for completeness
but was **not** verified because Maven is not installed on the development
machine; `build.bat` was used.

## Recorded run

The console output of a real run (JDK 25.0.3, tests + demo) is saved in
`outputs/fundamentals/java_baseline_run.txt`. From that run:

- gradient check max relative error: sigmoid 1.055e-10, tanh 1.468e-10
- XOR (2-4-2 tanh, Momentum lr 0.5): loss 0.7251 -> 0.000438 after 300 epochs, accuracy 1.00
- 3-class blobs (240 train / 60 test, 30 epochs, mini-batch 16), test accuracy 0.933-0.967
  depending on optimiser/activation (all six numbers are in the log)
- self-test: 11/11 checks passed

Loss is printed every epoch for the 3-class runs and every 30 epochs for XOR.
