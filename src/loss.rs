use crate::math::Matrix;

pub fn mse_loss(pred: &Matrix, target: &Matrix) -> (f64, Matrix) {
    assert_eq!(pred.rows, target.rows);
    assert_eq!(pred.cols, target.cols);
    let diff = pred.sub(target);
    let sq = diff.map(|x| x * x);
    let sum = sq.sum();
    // gradient dL/dy = pred - target
    let grad = diff;
    (0.5 * sum, grad)
}

pub fn cross_entropy_loss(pred: &Matrix, target: &Matrix) -> (f64, Matrix) {
    assert_eq!(pred.rows, target.rows);
    assert_eq!(pred.cols, target.cols);
    
    let epsilon = 1e-15;
    let mut loss = 0.0;
    let mut grad = pred.clone();
    
    for i in 0..pred.data.len() {
        let p = pred.data[i].max(epsilon).min(1.0 - epsilon);
        loss -= target.data[i] * p.ln();
        grad.data[i] = p - target.data[i];
    }
    
    (loss, grad)
}