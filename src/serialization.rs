use serde::{Serialize, Deserialize};
use std::fs::File;
use std::io::{Write, Read};
use crate::Matrix;

#[derive(Serialize, Deserialize)]
pub struct SerializableMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl From<&Matrix> for SerializableMatrix {
    fn from(m: &Matrix) -> Self {
        SerializableMatrix {
            rows: m.rows,
            cols: m.cols,
            data: m.data.clone(),
        }
    }
}

impl From<SerializableMatrix> for Matrix {
    fn from(sm: SerializableMatrix) -> Self {
        Matrix::from_vec(sm.rows, sm.cols, sm.data)
    }
}

#[derive(Serialize, Deserialize)]
pub struct SerializableDense {
    pub w: SerializableMatrix,
    pub b: SerializableMatrix,
}

#[derive(Serialize, Deserialize)]
pub enum LayerType {
    Dense(SerializableDense),
    ReLU,
    Sigmoid,
    Softmax,
}

#[derive(Serialize, Deserialize)]
pub struct SerializableModel {
    pub layers: Vec<LayerType>,
}

impl SerializableModel {
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        let mut file = File::create(path)?;
        file.write_all(json.as_bytes())?;
        println!("Model saved to {}", path);
        Ok(())
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let mut file = File::open(path)?;
        let mut contents = String::new();
        file.read_to_string(&mut contents)?;
        let model = serde_json::from_str(&contents)?;
        println!("Model loaded from {}", path);
        Ok(model)
    }
}