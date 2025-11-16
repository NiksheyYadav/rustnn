use crate::math::Matrix;

pub trait Layer {
    fn forward(&mut self, input: &Matrix) -> Matrix;
    fn backward(&mut self, grad_output: &Matrix) -> Matrix;
    fn update(&mut self, lr: f64);
    fn to_serializable(&self) -> crate::serialization::LayerType;
}

pub type LayerObj = Box<dyn Layer>;

pub struct Dense {
    pub w: Matrix,
    pub b: Matrix,
    input_cache: Option<Matrix>,
    grad_w: Matrix,
    grad_b: Matrix,
}

impl Dense {
    pub fn new(in_dim: usize, out_dim: usize) -> Self {
        let w = Matrix::random_uniform(out_dim, in_dim, -1.0, 1.0);
        let b = Matrix::zeros(out_dim, 1);
        let grad_w = Matrix::zeros(out_dim, in_dim);
        let grad_b = Matrix::zeros(out_dim, 1);
        Self { w, b, input_cache: None, grad_w, grad_b }
    }

    pub fn he_init(in_dim: usize, out_dim: usize) -> Self {
        let w = Matrix::he(out_dim, in_dim);
        let b = Matrix::zeros(out_dim, 1);
        let grad_w = Matrix::zeros(out_dim, in_dim);
        let grad_b = Matrix::zeros(out_dim, 1);
        Self { w, b, input_cache: None, grad_w, grad_b }
    }

    pub fn xavier_init(in_dim: usize, out_dim: usize) -> Self {
        let w = Matrix::xavier(out_dim, in_dim);
        let b = Matrix::zeros(out_dim, 1);
        let grad_w = Matrix::zeros(out_dim, in_dim);
        let grad_b = Matrix::zeros(out_dim, 1);
        Self { w, b, input_cache: None, grad_w, grad_b }
    }

    pub fn from_weights(w: Matrix, b: Matrix) -> Self {
        let grad_w = Matrix::zeros(w.rows, w.cols);
        let grad_b = Matrix::zeros(b.rows, b.cols);
        Self { w, b, input_cache: None, grad_w, grad_b }
    }
}

impl Layer for Dense {
    fn forward(&mut self, input: &Matrix) -> Matrix {
        let out = self.w.dot(input).add(&self.b);
        self.input_cache = Some(input.clone());
        out
    }

    fn backward(&mut self, grad_output: &Matrix) -> Matrix {
        let input = self.input_cache.as_ref().expect("No input cache for backward");
        let input_t = input.transpose();
        self.grad_w = grad_output.dot(&input_t);
        self.grad_b = grad_output.clone();
        let w_t = self.w.transpose();
        w_t.dot(grad_output)
    }

    fn update(&mut self, lr: f64) {
        let scaled = &self.grad_w * lr;
        for i in 0..self.w.data.len() {
            self.w.data[i] -= scaled.data[i];
        }
        let sb = &self.grad_b * lr;
        for i in 0..self.b.data.len() {
            self.b.data[i] -= sb.data[i];
        }
    }

    fn to_serializable(&self) -> crate::serialization::LayerType {
        use crate::serialization::{LayerType, SerializableDense, SerializableMatrix};
        LayerType::Dense(SerializableDense {
            w: SerializableMatrix::from(&self.w),
            b: SerializableMatrix::from(&self.b),
        })
    }
}

pub struct ReLU {
    cache: Option<Matrix>,
}

impl ReLU {
    pub fn new() -> Self { Self { cache: None } }
}

impl Layer for ReLU {
    fn forward(&mut self, input: &Matrix) -> Matrix {
        let out = input.map(|x| if x > 0.0 { x } else { 0.0 });
        self.cache = Some(input.clone());
        out
    }

    fn backward(&mut self, grad_output: &Matrix) -> Matrix {
        let input = self.cache.as_ref().expect("No cache");
        let out = input.map(|x| if x > 0.0 { 1.0 } else { 0.0 });
        grad_output.mul_elem(&out)
    }

    fn update(&mut self, _lr: f64) {}

    fn to_serializable(&self) -> crate::serialization::LayerType {
        crate::serialization::LayerType::ReLU
    }
}

pub struct Sigmoid {
    cache: Option<Matrix>,
}

impl Sigmoid {
    pub fn new() -> Self { Self { cache: None } }
}

impl Layer for Sigmoid {
    fn forward(&mut self, input: &Matrix) -> Matrix {
        let out = input.map(|x| 1.0 / (1.0 + (-x).exp()));
        self.cache = Some(out.clone());
        out
    }

    fn backward(&mut self, grad_output: &Matrix) -> Matrix {
        let activated = self.cache.as_ref().expect("No cache");
        let one = Matrix::ones(activated.rows, activated.cols);
        let deriv = activated.mul_elem(&one.sub(activated));
        grad_output.mul_elem(&deriv)
    }

    fn update(&mut self, _lr: f64) {}

    fn to_serializable(&self) -> crate::serialization::LayerType {
        crate::serialization::LayerType::Sigmoid
    }
}

pub struct Softmax {
    cache: Option<Matrix>,
}

impl Softmax {
    pub fn new() -> Self { Self { cache: None } }
}

impl Layer for Softmax {
    fn forward(&mut self, input: &Matrix) -> Matrix {
        let max_val = input.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exp_vals = input.map(|x| (x - max_val).exp());
        let sum = exp_vals.sum();
        let out = exp_vals.map(|x| x / sum);
        self.cache = Some(out.clone());
        out
    }

    fn backward(&mut self, grad_output: &Matrix) -> Matrix {
        grad_output.clone()
    }

    fn update(&mut self, _lr: f64) {}

    fn to_serializable(&self) -> crate::serialization::LayerType {
        crate::serialization::LayerType::Softmax
    }
}