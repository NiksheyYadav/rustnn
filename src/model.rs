use crate::math::Matrix;
use crate::layer::{LayerObj, Layer, Dense, ReLU, Sigmoid, Softmax};
use crate::serialization::{SerializableModel, LayerType};

pub struct Model {
    pub layers: Vec<LayerObj>,
}

impl Model {
    pub fn new() -> Self { 
        Self { layers: Vec::new() } 
    }

    pub fn add(&mut self, layer: LayerObj) {
        self.layers.push(layer);
    }

    pub fn forward(&mut self, input: &Matrix) -> Matrix {
        let mut x = input.clone();
        for l in self.layers.iter_mut() {
            x = l.forward(&x);
        }
        x
    }

    pub fn backward(&mut self, grad: &Matrix) {
        let mut g = grad.clone();
        for l in self.layers.iter_mut().rev() {
            g = l.backward(&g);
        }
    }

    pub fn update(&mut self, lr: f64) {
        for l in self.layers.iter_mut() {
            l.update(lr);
        }
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let serializable_layers: Vec<LayerType> = self.layers
            .iter()
            .map(|layer| layer.to_serializable())
            .collect();
        
        let serializable_model = SerializableModel {
            layers: serializable_layers,
        };
        
        serializable_model.save(path)
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let serializable_model = SerializableModel::load(path)?;
        let mut model = Model::new();
        
        for layer_type in serializable_model.layers {
            match layer_type {
                LayerType::Dense(dense) => {
                    let w = Matrix::from(dense.w);
                    let b = Matrix::from(dense.b);
                    model.add(Box::new(Dense::from_weights(w, b)));
                }
                LayerType::ReLU => {
                    model.add(Box::new(ReLU::new()));
                }
                LayerType::Sigmoid => {
                    model.add(Box::new(Sigmoid::new()));
                }
                LayerType::Softmax => {
                    model.add(Box::new(Softmax::new()));
                }
            }
        }
        
        Ok(model)
    }
}