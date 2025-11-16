# Building a Neural Network from Scratch in Rust

A comprehensive guide to implementing a fully functional neural network without external ML libraries.

## Table of Contents

1. [Overview](#overview)
2. [Mathematical Foundations](#mathematical-foundations)
3. [Project Structure](#project-structure)
4. [Core Implementation](#core-implementation)
5. [Complete Example](#complete-example)
6. [Performance Considerations](#performance-considerations)
7. [Resources & References](#resources--references)

---

## Overview
![alt text](image.png)
Building a neural network from scratch in Rust involves implementing:

- **Data structures** for matrices and weights
- **Forward propagation** (prediction)
- **Activation functions** (ReLU, Sigmoid, Softmax)
- **Loss functions** (Mean Squared Error, Cross-Entropy)
- **Backpropagation** (gradient computation)
- **Gradient descent** (weight updates)

Rust provides memory safety, performance, and zero-cost abstractions—making it excellent for this task.

### Why Rust?

- **Performance**: No garbage collection overhead
- **Memory Safety**: Compile-time checks prevent many bugs
- **Concurrency**: Safe parallel processing of large datasets
- **Control**: Direct memory management when needed

---

## Mathematical Foundations

### 1. Forward Propagation

For a layer with input \(a^{[l-1]}\), weights \(W^{[l]}\), and bias \(b^{[l]}\):

**Linear transformation:**
\[
z^{[l]} = W^{[l]} \cdot a^{[l-1]} + b^{[l]}
\]

**Activation:**
\[
a^{[l]} = \sigma(z^{[l]})
\]

### 2. Activation Functions

**Sigmoid:**
\[
\sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \sigma(z)(1 - \sigma(z))
\]

**ReLU:**
\[
f(z) = \max(0, z), \quad f'(z) = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{otherwise} \end{cases}
\]

**Softmax** (output layer):
\[
\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
\]

### 3. Loss Function

**Mean Squared Error:**
\[
L = \frac{1}{m} \sum_{i=1}^{m} (y_i - \hat{y}_i)^2
\]

**Cross-Entropy** (classification):
\[
L = -\frac{1}{m} \sum_{i=1}^{m} y_i \log(\hat{y}_i)
\]

### 4. Backpropagation

**Output layer error:**
\[
\delta^{[L]} = (y - \hat{y}) \odot \sigma'(z^{[L]})
\]

**Hidden layer error:**
\[
\delta^{[l]} = (W^{[l+1]T} \cdot \delta^{[l+1]}) \odot \sigma'(z^{[l]})
\]

**Weight gradients:**
\[
\frac{\partial L}{\partial W^{[l]}} = \frac{1}{m} \delta^{[l]} \cdot a^{[l-1]T}
\]

**Bias gradients:**
\[
\frac{\partial L}{\partial b^{[l]}} = \frac{1}{m} \sum_i \delta^{[l]}_i
\]

### 5. Gradient Descent Update

\[
W^{[l]} := W^{[l]} - \alpha \frac{\partial L}{\partial W^{[l]}}
\]

\[
b^{[l]} := b^{[l]} - \alpha \frac{\partial L}{\partial b^{[l]}}
\]

where \(\alpha\) is the learning rate.

---

## Project Structure

```
neural-network-rust/
├── Cargo.toml
├── src/
│   ├── main.rs
│   ├── matrix.rs          # Matrix operations
│   ├── activation.rs      # Activation functions
│   ├── loss.rs            # Loss functions
│   └── network.rs         # Neural network core
└── examples/
    └── xor_demo.rs        # XOR problem example
```

### Cargo.toml

```toml
[package]
name = "neural-network-rust"
version = "0.1.0"
edition = "2021"

[dependencies]
rand = "0.8"

[profile.release]
opt-level = 3
lto = true
```

---

## Core Implementation

### 1. Matrix Operations (`matrix.rs`)

```rust
use std::ops::{Add, Sub, Mul};

#[derive(Debug, Clone)]
pub struct Matrix {
    pub data: Vec<Vec<f32>>,
    pub rows: usize,
    pub cols: usize,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        Matrix {
            data: vec![vec![0.0; cols]; rows],
            rows,
            cols,
        }
    }

    pub fn random(rows: usize, cols: usize) -> Self {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let mut matrix = Matrix::new(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                matrix.data[i][j] = rng.gen_range(-1.0..1.0) * 0.5;
            }
        }
        matrix
    }

    // Matrix multiplication: self (m x n) * other (n x p) = result (m x p)
    pub fn dot(&self, other: &Matrix) -> Matrix {
        assert_eq!(self.cols, other.rows);
        let mut result = Matrix::new(self.rows, other.cols);
        
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut sum = 0.0;
                for k in 0..self.cols {
                    sum += self.data[i][k] * other.data[k][j];
                }
                result.data[i][j] = sum;
            }
        }
        result
    }

    // Element-wise multiplication (Hadamard product)
    pub fn multiply(&self, other: &Matrix) -> Matrix {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        let mut result = Matrix::new(self.rows, self.cols);
        
        for i in 0..self.rows {
            for j in 0..self.cols {
                result.data[i][j] = self.data[i][j] * other.data[i][j];
            }
        }
        result
    }

    // Transpose
    pub fn transpose(&self) -> Matrix {
        let mut result = Matrix::new(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                result.data[j][i] = self.data[i][j];
            }
        }
        result
    }

    // Element-wise addition with scalar
    pub fn add_scalar(&mut self, scalar: f32) {
        for i in 0..self.rows {
            for j in 0..self.cols {
                self.data[i][j] += scalar;
            }
        }
    }

    // Element-wise scalar multiplication
    pub fn scale(&mut self, scalar: f32) {
        for i in 0..self.rows {
            for j in 0..self.cols {
                self.data[i][j] *= scalar;
            }
        }
    }

    // Map function over all elements
    pub fn map<F>(&self, f: F) -> Matrix
    where
        F: Fn(f32) -> f32,
    {
        let mut result = Matrix::new(self.rows, self.cols);
        for i in 0..self.rows {
            for j in 0..self.cols {
                result.data[i][j] = f(self.data[i][j]);
            }
        }
        result
    }
}
```

### 2. Activation Functions (`activation.rs`)

```rust
use crate::matrix::Matrix;

pub fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

pub fn sigmoid_derivative(output: f32) -> f32 {
    output * (1.0 - output)
}

pub fn relu(z: f32) -> f32 {
    z.max(0.0)
}

pub fn relu_derivative(z: f32) -> f32 {
    if z > 0.0 { 1.0 } else { 0.0 }
}

pub fn softmax(z: &Matrix) -> Matrix {
    // Find max for numerical stability
    let mut max = f32::NEG_INFINITY;
    for i in 0..z.rows {
        for j in 0..z.cols {
            if z.data[i][j] > max {
                max = z.data[i][j];
            }
        }
    }

    // Shift by max and compute exp
    let mut exp_z = z.map(|x| (x - max).exp());
    
    // Sum for each row
    for i in 0..exp_z.rows {
        let mut row_sum = 0.0;
        for j in 0..exp_z.cols {
            row_sum += exp_z.data[i][j];
        }
        // Normalize
        for j in 0..exp_z.cols {
            exp_z.data[i][j] /= row_sum;
        }
    }
    
    exp_z
}

// Apply activation function to matrix
pub fn apply_activation(z: &Matrix, activation: &str) -> Matrix {
    match activation {
        "sigmoid" => z.map(sigmoid),
        "relu" => z.map(relu),
        "softmax" => softmax(z),
        "linear" => z.clone(),
        _ => panic!("Unknown activation function"),
    }
}

// Apply activation derivative to matrix
pub fn apply_activation_derivative(a: &Matrix, activation: &str) -> Matrix {
    match activation {
        "sigmoid" => a.map(sigmoid_derivative),
        "relu" => a.map(|z| relu_derivative(z)),
        _ => panic!("Unknown activation function"),
    }
}
```

### 3. Loss Functions (`loss.rs`)

```rust
use crate::matrix::Matrix;

pub fn mean_squared_error(predictions: &Matrix, targets: &Matrix) -> f32 {
    assert_eq!(predictions.rows, targets.rows);
    assert_eq!(predictions.cols, targets.cols);

    let mut sum = 0.0;
    let m = predictions.rows as f32;
    
    for i in 0..predictions.rows {
        for j in 0..predictions.cols {
            let diff = predictions.data[i][j] - targets.data[i][j];
            sum += diff * diff;
        }
    }
    
    sum / m
}

pub fn cross_entropy(predictions: &Matrix, targets: &Matrix) -> f32 {
    assert_eq!(predictions.rows, targets.rows);
    assert_eq!(predictions.cols, targets.cols);

    let mut sum = 0.0;
    let m = predictions.rows as f32;
    
    for i in 0..predictions.rows {
        for j in 0..predictions.cols {
            // Clamp to avoid log(0)
            let pred = predictions.data[i][j].clamp(1e-15, 1.0);
            sum += -targets.data[i][j] * pred.ln();
        }
    }
    
    sum / m
}
```

### 4. Neural Network Core (`network.rs`)

```rust
use crate::matrix::Matrix;
use crate::activation::{apply_activation, apply_activation_derivative};

pub struct Layer {
    pub weights: Matrix,
    pub bias: Matrix,
    pub activation: String,
}

pub struct NeuralNetwork {
    pub layers: Vec<Layer>,
    pub learning_rate: f32,
}

impl NeuralNetwork {
    pub fn new(learning_rate: f32) -> Self {
        NeuralNetwork {
            layers: Vec::new(),
            learning_rate,
        }
    }

    pub fn add_layer(&mut self, input_size: usize, output_size: usize, activation: &str) {
        let weights = Matrix::random(input_size, output_size);
        let bias = Matrix::new(1, output_size);
        
        self.layers.push(Layer {
            weights,
            bias,
            activation: activation.to_string(),
        });
    }

    // Forward propagation
    pub fn forward(&self, input: &Matrix) -> Vec<Matrix> {
        let mut activations = vec![input.clone()];
        let mut current = input.clone();

        for layer in &self.layers {
            // Linear transformation: z = a * W + b
            let mut z = current.dot(&layer.weights);
            z.add_scalar_matrix(&layer.bias);
            
            // Activation: a = σ(z)
            let a = apply_activation(&z, &layer.activation);
            activations.push(a.clone());
            current = a;
        }

        activations
    }

    // Backward propagation
    pub fn backward(&mut self, activations: &[Matrix], targets: &Matrix) {
        let num_layers = self.layers.len();
        let m = activations[0].rows as f32;

        // Output layer error
        let mut delta = {
            let predictions = &activations[num_layers];
            let mut diff = predictions.clone();
            for i in 0..diff.rows {
                for j in 0..diff.cols {
                    diff.data[i][j] -= targets.data[i][j];
                }
            }
            diff
        };

        // Backpropagate through layers
        for l in (0..num_layers).rev() {
            // Compute weight gradient: dW = (1/m) * δ^T * a^[l-1]
            let dW = {
                let delta_t = delta.transpose();
                let dw = delta_t.dot(&activations[l]);
                dw
            };

            // Compute bias gradient: db = (1/m) * sum(δ)
            let mut dB = Matrix::new(1, delta.cols);
            for j in 0..delta.cols {
                let mut sum = 0.0;
                for i in 0..delta.rows {
                    sum += delta.data[i][j];
                }
                dB.data[0][j] = sum / m;
            }

            // Update weights and bias
            let mut scaled_dW = dW.clone();
            scaled_dW.scale(self.learning_rate / m);
            
            for i in 0..self.layers[l].weights.rows {
                for j in 0..self.layers[l].weights.cols {
                    self.layers[l].weights.data[i][j] -= scaled_dW.data[i][j];
                }
            }

            for j in 0..self.layers[l].bias.cols {
                self.layers[l].bias.data[0][j] -= 
                    dB.data[0][j] * self.learning_rate;
            }

            // Propagate error to previous layer if not first layer
            if l > 0 {
                let weights_t = self.layers[l].weights.transpose();
                delta = delta.dot(&weights_t);
                
                let activation_derivative = 
                    apply_activation_derivative(&activations[l], &self.layers[l-1].activation);
                delta = delta.multiply(&activation_derivative);
            }
        }
    }

    pub fn train(&mut self, inputs: &Matrix, targets: &Matrix, epochs: usize) {
        for epoch in 0..epochs {
            let activations = self.forward(inputs);
            self.backward(&activations, targets);
            
            if epoch % 100 == 0 {
                let predictions = &activations[activations.len() - 1];
                let loss = crate::loss::mean_squared_error(predictions, targets);
                println!("Epoch {}: Loss = {:.6}", epoch, loss);
            }
        }
    }

    pub fn predict(&self, input: &Matrix) -> Matrix {
        let activations = self.forward(input);
        activations[activations.len() - 1].clone()
    }
}

// Helper method for matrix
impl Matrix {
    pub fn add_scalar_matrix(&mut self, other: &Matrix) {
        for i in 0..self.rows {
            for j in 0..self.cols {
                self.data[i][j] += other.data[0][j];
            }
        }
    }
}
```

---

## Complete Example

### XOR Problem (`examples/xor_demo.rs`)

```rust
use neural_network_rust::{Matrix, NeuralNetwork};

fn main() {
    // Training data for XOR
    let inputs = Matrix {
        data: vec![
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
        ],
        rows: 4,
        cols: 2,
    };

    let targets = Matrix {
        data: vec![
            vec![0.0],
            vec![1.0],
            vec![1.0],
            vec![0.0],
        ],
        rows: 4,
        cols: 1,
    };

    // Create network
    let mut nn = NeuralNetwork::new(0.1); // learning rate = 0.1
    nn.add_layer(2, 4, "relu");           // Input to hidden
    nn.add_layer(4, 1, "sigmoid");        // Hidden to output

    // Train
    println!("Training XOR network...");
    nn.train(&inputs, &targets, 10000);

    // Test
    println!("\nTesting...");
    for i in 0..4 {
        let input = Matrix {
            data: vec![inputs.data[i].clone()],
            rows: 1,
            cols: 2,
        };
        let output = nn.predict(&input);
        println!(
            "Input: [{:.1}, {:.1}] → Output: {:.4} (Expected: {:.0})",
            input.data[0][0], input.data[0][1], 
            output.data[0][0], targets.data[i][0]
        );
    }
}
```

### Building and Running

```bash
# Build
cargo build --release

# Run example
cargo run --release --example xor_demo

# Optimize for your CPU
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

---

## Performance Considerations

### 1. Parallelization

Use Rayon for parallel matrix operations:

```toml
[dependencies]
rayon = "1.7"
```

### 2. SIMD Optimization

Rust's compiler can auto-vectorize loops. Enable with:

```bash
RUSTFLAGS="-C target-cpu=native -C opt-level=3" cargo build --release
```

### 3. Memory Layout

- Use row-major matrices for better cache locality
- Pre-allocate vectors to avoid reallocations
- Use stack allocation for small matrices

### 4. Benchmarking

```rust
use std::time::Instant;

let start = Instant::now();
// ... your code ...
let elapsed = start.elapsed();
println!("Time: {:?}", elapsed);
```

---

## Performance Benchmarks

Based on typical implementations:

- **Forward pass**: ~100k samples/sec (single layer)
- **Training MNIST**: ~60k samples in seconds
- **Test accuracy on MNIST**: 97-99%
- **Memory usage**: Minimal, no garbage collection overhead

---

## Tips for Success

1. **Start simple**: Begin with the XOR problem before complex tasks
2. **Verify gradients**: Implement numerical gradient checking
3. **Normalize inputs**: Scale data to [-1, 1] or [0, 1]
4. **Learning rate tuning**: Start with 0.01-0.1 and adjust
5. **Batch training**: Process multiple samples for better gradients
6. **Weight initialization**: Random values help break symmetry
7. **Use validation**: Split data into train/validation sets

---

## Resources & References

- **Neural Networks Paper**: "Backpropagation" Wikipedia
- **Deep Learning Book**: https://www.deeplearningbook.org/
- **Matrix Math**: https://mathworld.wolfram.com/Matrix.html
- **Rust Documentation**: https://doc.rust-lang.org/
- **Example Projects**:
  - MNIST_In_Rust: GitHub repo with full implementation
  - xor-neural-network: Minimal XOR implementation
  - Rust-NN: Handwritten digit recognition

---

## Next Steps

1. **Extend to multiple hidden layers** for deeper networks
2. **Implement different optimizers** (Adam, RMSprop, Momentum)
3. **Add regularization** (L1, L2, Dropout)
4. **Implement convolutional layers** for image processing
5. **Support recurrent architectures** for sequential data
6. **GPU acceleration** using CUDA or Metal

---

## Common Issues

### "Gradients Not Decreasing"
- Check learning rate (too high/low)
- Verify gradient computation
- Normalize input data

### "Memory Issues"
- Use mini-batch training
- Process data in chunks
- Monitor heap allocations

### "Poor Accuracy"
- Increase hidden layer size
- Train longer
- Adjust learning rate
- Use better weight initialization

---

This guide provides a solid foundation for building production-ready neural networks from scratch in Rust!
