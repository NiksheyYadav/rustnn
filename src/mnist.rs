use std::fs;
use image::io::Reader as ImageReader;
use crate::Matrix;

/// Loads MNIST images and labels from a directory structure.
///
/// # Arguments
/// * `base_dir` - Path to the base directory (e.g., "MNIST Dataset JPG format/MNIST - JPG - training")
///
/// # Returns
/// A tuple (images, labels):
/// - images: Vec<Matrix> (each image as a column vector, normalized to [0,1])
/// - labels: Vec<usize> (the digit label)
pub fn load_mnist_images(base_dir: &str) -> (Vec<Matrix>, Vec<usize>) {
    let mut images = Vec::new();
    let mut labels = Vec::new();
    for digit in 0..10 {
        let digit_dir = format!("{}/{}", base_dir, digit);
        if let Ok(entries) = fs::read_dir(&digit_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().map(|e| e == "jpg" || e == "jpeg" || e == "png").unwrap_or(false) {
                    match ImageReader::open(&path) {
                        Ok(reader) => match reader.decode() {
                            Ok(img) => {
                                let gray = img.to_luma8();
                                let pixels: Vec<f64> = gray.pixels().map(|p| p[0] as f64 / 255.0).collect();
                                let m = Matrix::from_vec(pixels.len(), 1, pixels);
                                images.push(m);
                                labels.push(digit);
                            },
                            Err(_) => {}
                        },
                        Err(_) => {}
                    }
                }
            }
        }
    }
    (images, labels)
}