pub mod mnist;
pub use mnist::load_mnist_images;
pub mod math;
pub mod layer;
pub mod loss;
pub mod model;
pub mod serialization;

pub use math::Matrix;
pub use layer::{Dense, ReLU, Sigmoid, Softmax, LayerObj};
pub use loss::{mse_loss, cross_entropy_loss};
pub use model::Model;