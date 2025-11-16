use rustnn::{Model, Dense, ReLU, Softmax, Matrix};
use rustnn::load_mnist_images;
use rustnn::loss::cross_entropy_loss;
use plotters::prelude::*;

fn vec_to_col(v: &[f64]) -> Matrix {
    Matrix::from_vec(v.len(), 1, v.to_vec())
}

fn one_hot(label: usize, num_classes: usize) -> Matrix {
    let mut data = vec![0.0; num_classes];
    data[label] = 1.0;
    Matrix::from_vec(num_classes, 1, data)
}

fn argmax(m: &Matrix) -> usize {
    m.data.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx)
        .unwrap()
}

fn calculate_accuracy(model: &mut Model, images: &[Matrix], labels: &[usize]) -> f64 {
    let mut correct = 0;
    for (img, &label) in images.iter().zip(labels.iter()) {
        let pred = model.forward(img);
        if argmax(&pred) == label {
            correct += 1;
        }
    }
    correct as f64 / images.len() as f64
}

fn plot_metrics(
    train_losses: &[f64],
    val_losses: &[f64],
    train_accs: &[f64],
    val_accs: &[f64],
) -> Result<(), Box<dyn std::error::Error>> {
    // Plot losses
    let root = BitMapBackend::new("mnist_loss.png", (800, 600)).into_drawing_area();
    root.fill(&WHITE)?;
    
    let max_loss = train_losses.iter()
        .chain(val_losses.iter())
        .cloned()
        .fold(0.0, f64::max);
    
    let mut chart = ChartBuilder::on(&root)
        .caption("MNIST Training Loss", ("sans-serif", 40))
        .margin(10)
        .x_label_area_size(40)
        .y_label_area_size(50)
        .build_cartesian_2d(0..train_losses.len(), 0.0..max_loss)?;

    chart.configure_mesh()
        .x_desc("Epoch")
        .y_desc("Loss")
        .draw()?;

    chart.draw_series(LineSeries::new(
        train_losses.iter().enumerate().map(|(i, &v)| (i, v)),
        &RED,
    ))?.label("Train Loss")
    .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &RED));

    chart.draw_series(LineSeries::new(
        val_losses.iter().enumerate().map(|(i, &v)| (i, v)),
        &BLUE,
    ))?.label("Val Loss")
    .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &BLUE));

    chart.configure_series_labels()
        .background_style(&WHITE.mix(0.8))
        .border_style(&BLACK)
        .draw()?;

    root.present()?;

    // Plot accuracy
    let root = BitMapBackend::new("mnist_accuracy.png", (800, 600)).into_drawing_area();
    root.fill(&WHITE)?;
    
    let mut chart = ChartBuilder::on(&root)
        .caption("MNIST Training Accuracy", ("sans-serif", 40))
        .margin(10)
        .x_label_area_size(40)
        .y_label_area_size(50)
        .build_cartesian_2d(0..train_accs.len(), 0.0..1.0)?;

    chart.configure_mesh()
        .x_desc("Epoch")
        .y_desc("Accuracy")
        .draw()?;

    chart.draw_series(LineSeries::new(
        train_accs.iter().enumerate().map(|(i, &v)| (i, v)),
        &RED,
    ))?.label("Train Acc")
    .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &RED));

    chart.draw_series(LineSeries::new(
        val_accs.iter().enumerate().map(|(i, &v)| (i, v)),
        &BLUE,
    ))?.label("Val Acc")
    .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &BLUE));

    chart.configure_series_labels()
        .background_style(&WHITE.mix(0.8))
        .border_style(&BLACK)
        .draw()?;

    root.present()?;
    Ok(())
}

fn main() {
    println!("Loading MNIST dataset...");
    let (images, labels) = load_mnist_images("MNIST Dataset JPG format/MNIST - JPG - training");
    println!("Loaded {} images", images.len());

    // Split into train and validation (80/20)
    let split_idx = (images.len() as f64 * 0.8) as usize;
    let train_images = images[..split_idx].to_vec();
    let train_labels = labels[..split_idx].to_vec();
    let val_images = images[split_idx..].to_vec();
    let val_labels = labels[split_idx..].to_vec();

    println!("Train set: {} images", train_images.len());
    println!("Val set: {} images", val_images.len());

    // Create model
    let input_size = train_images[0].data.len();
    let mut model = Model::new();
    model.add(Box::new(Dense::he_init(input_size, 128)));
    model.add(Box::new(ReLU::new()));
    model.add(Box::new(Dense::he_init(128, 64)));
    model.add(Box::new(ReLU::new()));
    model.add(Box::new(Dense::he_init(64, 10)));
    model.add(Box::new(Softmax::new()));

    println!("\nModel architecture:");
    println!("Input: {} -> Dense(128) -> ReLU -> Dense(64) -> ReLU -> Dense(10) -> Softmax", input_size);

    let mut train_losses = Vec::new();
    let mut val_losses = Vec::new();
    let mut train_accs = Vec::new();
    let mut val_accs = Vec::new();

    let initial_lr = 0.01;
    let epochs = 50;
    let batch_size = 32;

    println!("\nStarting training...\n");

    for epoch in 1..=epochs {
        let lr = initial_lr / (1.0 + epoch as f64 * 0.001);
        let mut total_loss = 0.0;

        // Mini-batch training
        for batch_start in (0..train_images.len()).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(train_images.len());
            let mut batch_loss = 0.0;

            for i in batch_start..batch_end {
                let img = &train_images[i];
                let target = one_hot(train_labels[i], 10);
                
                let pred = model.forward(img);
                let (loss, grad) = cross_entropy_loss(&pred, &target);
                batch_loss += loss;
                model.backward(&grad);
            }

            model.update(lr);
            total_loss += batch_loss;
        }

        let avg_train_loss = total_loss / train_images.len() as f64;
        train_losses.push(avg_train_loss);

        // Calculate validation loss
        let mut val_loss = 0.0;
        for (img, &label) in val_images.iter().zip(val_labels.iter()) {
            let pred = model.forward(img);
            let target = one_hot(label, 10);
            let (loss, _) = cross_entropy_loss(&pred, &target);
            val_loss += loss;
        }
        val_loss /= val_images.len() as f64;
        val_losses.push(val_loss);

        // Calculate accuracies every 5 epochs
        if epoch % 5 == 0 || epoch == 1 {
            let train_acc = calculate_accuracy(&mut model, &train_images, &train_labels);
            let val_acc = calculate_accuracy(&mut model, &val_images, &val_labels);
            train_accs.push(train_acc);
            val_accs.push(val_acc);

            println!(
                "Epoch {:3} | LR: {:.5} | Train Loss: {:.4} | Val Loss: {:.4} | Train Acc: {:.2}% | Val Acc: {:.2}%",
                epoch, lr, avg_train_loss, val_loss, train_acc * 100.0, val_acc * 100.0
            );
        } else {
            println!(
                "Epoch {:3} | LR: {:.5} | Train Loss: {:.4} | Val Loss: {:.4}",
                epoch, lr, avg_train_loss, val_loss
            );
        }
    }

    // Final accuracy
    let final_train_acc = calculate_accuracy(&mut model, &train_images, &train_labels);
    let final_val_acc = calculate_accuracy(&mut model, &val_images, &val_labels);
    
    println!("\n=== Training Complete ===");
    println!("Final Train Accuracy: {:.2}%", final_train_acc * 100.0);
    println!("Final Val Accuracy: {:.2}%", final_val_acc * 100.0);

    // Save model
    println!("\nSaving model to 'mnist_model.json'...");
    match model.save("mnist_model.json") {
        Ok(_) => println!("✓ Model saved successfully!"),
        Err(e) => println!("✗ Error saving model: {}", e),
    }

    // Test loading the model
    println!("\nTesting model loading...");
    match Model::load("mnist_model.json") {
        Ok(mut loaded_model) => {
            let loaded_acc = calculate_accuracy(&mut loaded_model, &val_images, &val_labels);
            println!("✓ Model loaded successfully!");
            println!("  Loaded model accuracy: {:.2}%", loaded_acc * 100.0);
        }
        Err(e) => println!("✗ Error loading model: {}", e),
    }

    // Show some predictions
    println!("\n=== Sample Predictions ===");
    for i in 0..10 {
        let pred = model.forward(&val_images[i]);
        let predicted_label = argmax(&pred);
        let confidence = pred.data[predicted_label] * 100.0;
        println!(
            "True: {} | Predicted: {} | Confidence: {:.1}%",
            val_labels[i], predicted_label, confidence
        );
    }

    // Plot metrics
    println!("\nGenerating plots...");
    match plot_metrics(&train_losses, &val_losses, &train_accs, &val_accs) {
        Ok(_) => println!("✓ Plots saved: mnist_loss.png, mnist_accuracy.png"),
        Err(e) => println!("✗ Error creating plots: {}", e),
    }
}