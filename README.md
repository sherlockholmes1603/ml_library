# ml_library

A from-scratch C++17 ML library built on top of [Eigen3](https://eigen.tuxfamily.org/) —
tensors, reverse-mode autograd, layers, optimizers, logistic regression, and an
ANN (MLP) — written for learning and for playing with CUDA kernels later.

Licensed under the **GNU GPL v3** (see [LICENSE](LICENSE)). Yes, because
licensing a nonexistent product GPL is funny. 😂

## Features

- **`Tensor`** — `Eigen::MatrixXf` wrapper with gradients (`grad`) and a
  raw-pointer computation graph. Operations (`+ - * ^`, transpose, relu,
  sigmoid, tanh, softmax) build a DAG; `Tensor::backward()` runs
  reverse-mode autodiff from any node.
- **Losses** — MSE, MAE, cross-entropy, softmax+cross-entropy (numerically
  stable, fused), binary cross-entropy.
- **Layers** — `linear` (xavier init) and activation `Module`s; compose them
  manually or via `ANN`, which takes a dims vector and builds the MLP.
- **Optimizers** — SGD (no momentum), SGD+Momentum, Adam, RMSProp, Adagrad.
- **Models** — `LinearRegression`, `LogisticRegression` (binary + softmax
  multiclass), `ANN` (arbitrary-depth MLP).
- **Tests** — GoogleTest suite (`./run.sh test`), including leak checks via
  `Tensor::active_tensors`, built with AddressSanitizer.

## Quick start

```bash
./run.sh run    # builds and runs the demo app
./run.sh test   # builds and runs the GoogleTest suite
```

Manual build:

```bash
cmake -S . -B build
cmake --build build
./build/tests/ml_lib_tests
```

## Project layout

```
├── include/
│   ├── tensor.hpp            # Core tensor + autograd ops + losses
│   ├── graph.hpp             # Graph: owns/tracks tensors for batch cleanup
│   ├── module.hpp            # Module interface + ReLU/Sigmoid/Tanh
│   ├── sequential.hpp        # Sequential container
│   ├── linear.hpp            # Dense layer (xavier init)
│   ├── optimizer.hpp         # SGD / Adam / RMSProp / Adagrad
│   ├── linear_regression.hpp # Linear regression model
│   ├── logistic_regression.hpp # Binary + multiclass logistic regression
│   └── ANN.hpp               # Arbitrary-depth MLP
├── src/                      # Corresponding implementations
├── apps/main.cpp             # Demo
├── tests/                    # GoogleTest suite
└── data/                     # Test datasets (gitignored, auto-downloaded)
```

## Test datasets

Tests that need real data (e.g. the ANN tests use the classic
[Iris dataset](https://archive.ics.uci.edu/dataset/53/iris)) auto-download it
at CMake configure time:

- The file lands in `data/`, which is gitignored.
- Only fetched when missing — offline `cmake configure` prints a warning, and
  dataset-dependent tests *skip themselves* instead of failing, so you can
  still build and run everything else.
- To force a re-download: `rm data/iris.data && cmake -S . -B build`.

The tests then assert real training behavior on the data: loss decreases over
epochs, held-out accuracy above threshold, probabilities well-formed, and no
tensor leaks across the training loop.

## Roadmap

- [ ] **CNN** — convolution layers, pooling, and a `Conv` module fitting the existing
      `Module`/`Tensor` autograd graph.
- [ ] **PyTorch tests** — port the GTest training scenarios to Python (PyTorch as the
      reference implementation) and compare losses/gradients numerically.
- [ ] **CUDA programming** — port the compute kernels of all four ML models to GPU:
      - [ ] Linear Regression
      - [ ] Logistic Regression
      - [ ] ANN (MLP)
      - [ ] CNN
      Start with the natural candidates in `src/tensor.cpp` (element-wise ops) and
      `Tensor::operator*` (matmul), then `linear.cpp`'s fused forward/backward.

## License

GPL-3.0-or-later (full text in [LICENSE](LICENSE)).

Developed by Chahak Jethani. Generated with the help of Mistral Vibe.
