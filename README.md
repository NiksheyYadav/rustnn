# rust-nn-from-scratch

Minimal neural network implementation in Rust from scratch.

What you'll find here
- A tiny Matrix implementation (no heavy deps)
- Dense layer, ReLU and Sigmoid activations
- MSE loss and SGD update rule
- Small example that trains on XOR

Build

```cmd
cargo build
```

Run tests

```cmd
cargo test
```

Run the training example

```cmd
cargo run --bin train
```

Dataset Link
https://github.com/teavanist/MNIST-JPG

Design notes
- This intentionally keeps shapes simple: column vectors (n x 1). The example uses single-sample training.
- Small, clear code to follow the training pipeline: forward, compute loss, backprop, update, check convergence.
