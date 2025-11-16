use rustnn::{Model, Dense, ReLU, Matrix};
use rustnn::loss::mse_loss;

fn vec_to_col(v: &[f64]) -> Matrix {
    Matrix::from_vec(v.len(), 1, v.to_vec())
}

#[test]
fn training_reduces_loss() {
    let xs = vec![
        vec![0.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        vec![1.0, 1.0],
    ];
    let ys = vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]];

    let mut model = Model::new();
    model.add(Box::new(Dense::new(2, 4)));
    model.add(Box::new(ReLU::new()));
    model.add(Box::new(Dense::new(4, 1)));

    // compute initial loss
    let mut init_loss = 0.0;
    for (x,y) in xs.iter().zip(ys.iter()) {
        let p = model.forward(&vec_to_col(x));
        let (l, _) = mse_loss(&p, &vec_to_col(y));
        init_loss += l;
    }

    // train a bit
    let lr = 0.1;
    for _ in 0..2000 {
        for (x,y) in xs.iter().zip(ys.iter()) {
            let p = model.forward(&vec_to_col(x));
            let (_l, grad) = mse_loss(&p, &vec_to_col(y));
            model.backward(&grad);
            model.update(lr);
        }
    }

    let mut final_loss = 0.0;
    for (x,y) in xs.iter().zip(ys.iter()) {
        let p = model.forward(&vec_to_col(x));
        let (l, _) = mse_loss(&p, &vec_to_col(y));
        final_loss += l;
    }

    assert!(final_loss < init_loss, "training did not reduce loss");
}
