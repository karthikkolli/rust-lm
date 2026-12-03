use rust_lm::{Tensor, Shape, Device, DType};
use rust_lm::init::{Init, randn, rand, uniform, normal};
use rust_lm::nn::{Linear, Module};

const TOLERANCE: f32 = 0.15; // 15% tolerance for statistical tests

/// Get the mean of a tensor
fn tensor_mean(tensor: &Tensor) -> f32 {
    let numel = tensor.shape().numel();
    let mut sum = 0.0;

    match &tensor.data {
        rust_lm::tensor::TensorData::Cpu(storage) => {
            let storage = storage.read().unwrap();
            for i in 0..numel {
                sum += storage.get_f32(i);
            }
        }
        #[cfg(feature = "cuda")]
        _ => panic!("Expected CPU tensor"),
    }

    sum / numel as f32
}

/// Get the standard deviation of a tensor
fn tensor_std(tensor: &Tensor) -> f32 {
    let mean = tensor_mean(tensor);
    let numel = tensor.shape().numel();
    let mut sum_sq_diff = 0.0;

    match &tensor.data {
        rust_lm::tensor::TensorData::Cpu(storage) => {
            let storage = storage.read().unwrap();
            for i in 0..numel {
                let val = storage.get_f32(i);
                let diff = val - mean;
                sum_sq_diff += diff * diff;
            }
        }
        #[cfg(feature = "cuda")]
        _ => panic!("Expected CPU tensor"),
    }

    (sum_sq_diff / numel as f32).sqrt()
}

/// Get min and max values of a tensor
fn tensor_min_max(tensor: &Tensor) -> (f32, f32) {
    let numel = tensor.shape().numel();
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;

    match &tensor.data {
        rust_lm::tensor::TensorData::Cpu(storage) => {
            let storage = storage.read().unwrap();
            for i in 0..numel {
                let val = storage.get_f32(i);
                min = min.min(val);
                max = max.max(val);
            }
        }
        #[cfg(feature = "cuda")]
        _ => panic!("Expected CPU tensor"),
    }

    (min, max)
}

#[test]
fn test_xavier_uniform_init() {
    let shape = Shape::new(vec![100, 50]);
    let tensor = Init::XavierUniform.init(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    // Calculate expected bound: sqrt(6 / (fan_in + fan_out))
    let fan_in = 50;
    let fan_out = 100;
    let expected_bound = (6.0 / (fan_in + fan_out) as f32).sqrt();

    let (min, max) = tensor_min_max(&tensor);

    // Values should be in range [-bound, bound]
    assert!(min >= -expected_bound - 0.01, "Min value {} should be >= {}", min, -expected_bound);
    assert!(max <= expected_bound + 0.01, "Max value {} should be <= {}", max, expected_bound);

    // Mean should be close to 0
    let mean = tensor_mean(&tensor);
    assert!(mean.abs() < 0.1, "Mean {} should be close to 0", mean);
}

#[test]
fn test_xavier_normal_init() {
    let shape = Shape::new(vec![100, 50]);
    let tensor = Init::XavierNormal.init(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    // Calculate expected std: sqrt(2 / (fan_in + fan_out))
    let fan_in = 50;
    let fan_out = 100;
    let expected_std = (2.0 / (fan_in + fan_out) as f32).sqrt();

    let mean = tensor_mean(&tensor);
    let std = tensor_std(&tensor);

    // Mean should be close to 0
    assert!(mean.abs() < 0.1, "Mean {} should be close to 0", mean);

    // Std should be close to expected value (within tolerance)
    let std_error = (std - expected_std).abs() / expected_std;
    assert!(
        std_error < TOLERANCE,
        "Std {} differs from expected {} by {:.1}%",
        std,
        expected_std,
        std_error * 100.0
    );
}

#[test]
fn test_kaiming_uniform_init() {
    let shape = Shape::new(vec![100, 50]);
    let tensor = Init::KaimingUniform.init(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    // Calculate expected bound: sqrt(6 / fan_in)
    let fan_in = 50;
    let expected_bound = (6.0 / fan_in as f32).sqrt();

    let (min, max) = tensor_min_max(&tensor);

    // Values should be in range [-bound, bound]
    assert!(min >= -expected_bound - 0.01, "Min value {} should be >= {}", min, -expected_bound);
    assert!(max <= expected_bound + 0.01, "Max value {} should be <= {}", max, expected_bound);

    // Mean should be close to 0
    let mean = tensor_mean(&tensor);
    assert!(mean.abs() < 0.1, "Mean {} should be close to 0", mean);
}

#[test]
fn test_kaiming_normal_init() {
    let shape = Shape::new(vec![100, 50]);
    let tensor = Init::KaimingNormal.init(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    // Calculate expected std: sqrt(2 / fan_in)
    let fan_in = 50;
    let expected_std = (2.0 / fan_in as f32).sqrt();

    let mean = tensor_mean(&tensor);
    let std = tensor_std(&tensor);

    // Mean should be close to 0
    assert!(mean.abs() < 0.1, "Mean {} should be close to 0", mean);

    // Std should be close to expected value (within tolerance)
    let std_error = (std - expected_std).abs() / expected_std;
    assert!(
        std_error < TOLERANCE,
        "Std {} differs from expected {} by {:.1}%",
        std,
        expected_std,
        std_error * 100.0
    );
}

#[test]
fn test_constant_init() {
    let shape = Shape::new(vec![10, 10]);
    let value = 3.14;
    let tensor = Init::Constant(value).init(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    let mean = tensor_mean(&tensor);
    let std = tensor_std(&tensor);

    assert!(
        (mean - value).abs() < 1e-5,
        "Mean {} should equal constant value {} (diff: {})",
        mean,
        value,
        (mean - value).abs()
    );
    assert!(std < 1e-5, "Std {} should be 0 for constant init", std);
}

#[test]
fn test_zeros_init() {
    let shape = Shape::new(vec![10, 10]);
    let tensor = Init::Zeros.init(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    let mean = tensor_mean(&tensor);
    let std = tensor_std(&tensor);

    assert!(mean.abs() < 1e-6, "Mean should be 0");
    assert!(std < 1e-6, "Std should be 0");
}

#[test]
fn test_ones_init() {
    let shape = Shape::new(vec![10, 10]);
    let tensor = Init::Ones.init(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    let mean = tensor_mean(&tensor);

    assert!((mean - 1.0).abs() < 1e-6, "Mean should be 1");
}

#[test]
fn test_uniform_init() {
    let shape = Shape::new(vec![100, 100]);
    let low = -2.0;
    let high = 3.0;
    let tensor = Init::Uniform { low, high }.init(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    let (min, max) = tensor_min_max(&tensor);

    // Values should be in [low, high)
    assert!(min >= low, "Min value {} should be >= {}", min, low);
    assert!(max < high, "Max value {} should be < {}", max, high);

    // Mean should be approximately (low + high) / 2
    let expected_mean = (low + high) / 2.0;
    let mean = tensor_mean(&tensor);
    let mean_error = (mean - expected_mean).abs() / expected_mean.abs();

    assert!(
        mean_error < TOLERANCE,
        "Mean {} should be close to {}",
        mean,
        expected_mean
    );
}

#[test]
fn test_normal_init() {
    let shape = Shape::new(vec![100, 100]);
    let expected_mean = 5.0;
    let expected_std = 2.0;
    let tensor = Init::Normal { mean: expected_mean, std: expected_std }
        .init(shape.clone(), DType::FP32, Device::Cpu)
        .unwrap();

    let mean = tensor_mean(&tensor);
    let std = tensor_std(&tensor);

    // Mean should be close to expected
    let mean_error = (mean - expected_mean).abs() / expected_mean.abs();
    assert!(
        mean_error < TOLERANCE,
        "Mean {} should be close to {}",
        mean,
        expected_mean
    );

    // Std should be close to expected
    let std_error = (std - expected_std).abs() / expected_std;
    assert!(
        std_error < TOLERANCE,
        "Std {} should be close to {}",
        std,
        expected_std
    );
}

#[test]
fn test_randn_helper() {
    let shape = Shape::new(vec![50, 50]);
    let tensor = randn(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    let mean = tensor_mean(&tensor);
    let std = tensor_std(&tensor);

    // Should be N(0, 1)
    assert!(mean.abs() < 0.15, "Mean {} should be close to 0", mean);
    assert!((std - 1.0).abs() < 0.15, "Std {} should be close to 1", std);
}

#[test]
fn test_rand_helper() {
    let shape = Shape::new(vec![50, 50]);
    let tensor = rand(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    let (min, max) = tensor_min_max(&tensor);

    // Should be in [0, 1)
    assert!(min >= 0.0, "Min should be >= 0");
    assert!(max < 1.0, "Max should be < 1");
}

#[test]
fn test_uniform_helper() {
    let shape = Shape::new(vec![50, 50]);
    let tensor = uniform(shape.clone(), -5.0, 5.0, DType::FP32, Device::Cpu).unwrap();

    let (min, max) = tensor_min_max(&tensor);

    assert!(min >= -5.0, "Min should be >= -5");
    assert!(max < 5.0, "Max should be < 5");
}

#[test]
fn test_normal_helper() {
    let shape = Shape::new(vec![50, 50]);
    let tensor = normal(shape.clone(), 10.0, 3.0, DType::FP32, Device::Cpu).unwrap();

    let mean = tensor_mean(&tensor);
    let std = tensor_std(&tensor);

    assert!((mean - 10.0).abs() / 10.0 < TOLERANCE, "Mean should be close to 10");
    assert!((std - 3.0).abs() / 3.0 < TOLERANCE, "Std should be close to 3");
}

#[test]
fn test_linear_layer_initialization() {
    // Test that Linear layer now uses non-zero initialization
    let layer = Linear::new(256, 128, true, DType::FP32, Device::Cpu).unwrap();

    let params = layer.parameters();
    let weight = params[0];

    // Weight should not be all zeros
    let mean = tensor_mean(weight);
    let std = tensor_std(weight);

    assert!(std > 0.01, "Weights should not be all zeros (std={})", std);
    assert!(mean.abs() < 0.2, "Mean should be close to 0 for Kaiming init");

    // Verify it's using Kaiming initialization
    let fan_in = 256;
    let expected_std = (2.0 / fan_in as f32).sqrt();
    let std_error = (std - expected_std).abs() / expected_std;

    assert!(
        std_error < TOLERANCE,
        "Std {} should match Kaiming init expected {}",
        std,
        expected_std
    );
}

#[test]
fn test_linear_layer_custom_init() {
    // Test custom initialization
    let layer = Linear::new_with_init(
        256,
        128,
        true,
        Init::XavierNormal,
        DType::FP32,
        Device::Cpu
    ).unwrap();

    let params = layer.parameters();
    let weight = params[0];

    let std = tensor_std(weight);

    // Verify it's using Xavier initialization
    let fan_in = 256;
    let fan_out = 128;
    let expected_std = (2.0 / (fan_in + fan_out) as f32).sqrt();
    let std_error = (std - expected_std).abs() / expected_std;

    assert!(
        std_error < TOLERANCE,
        "Std {} should match Xavier init expected {}",
        std,
        expected_std
    );
}

#[test]
fn test_linear_layer_dtype() {
    // Test that Linear layer respects dtype parameter
    let layer_fp32 = Linear::new(64, 32, true, DType::FP32, Device::Cpu).unwrap();
    let params_fp32 = layer_fp32.parameters();
    assert_eq!(params_fp32[0].dtype(), DType::FP32, "Weight should be FP32");

    // Note: FP16/BF16 conversion may not preserve exact values, so just test dtype
    let layer_fp16 = Linear::new(64, 32, true, DType::FP16, Device::Cpu).unwrap();
    let params_fp16 = layer_fp16.parameters();
    assert_eq!(params_fp16[0].dtype(), DType::FP16, "Weight should be FP16");
}

#[test]
fn test_different_shapes() {
    // Test that fan calculation works for different shapes

    // 1D tensor
    let tensor = Init::KaimingNormal.init(
        Shape::new(vec![100]),
        DType::FP32,
        Device::Cpu
    ).unwrap();
    assert!(tensor_std(&tensor) > 0.0);

    // 2D tensor (Linear layer)
    let tensor = Init::KaimingNormal.init(
        Shape::new(vec![100, 50]),
        DType::FP32,
        Device::Cpu
    ).unwrap();
    assert!(tensor_std(&tensor) > 0.0);

    // 4D tensor (Conv layer simulation)
    let tensor = Init::KaimingNormal.init(
        Shape::new(vec![64, 32, 3, 3]),
        DType::FP32,
        Device::Cpu
    ).unwrap();
    assert!(tensor_std(&tensor) > 0.0);
}

#[test]
fn test_initialization_reproducibility() {
    // Test that initialization produces different results each time (random)
    let shape = Shape::new(vec![10, 10]);

    let tensor1 = Init::KaimingNormal.init(shape.clone(), DType::FP32, Device::Cpu).unwrap();
    let tensor2 = Init::KaimingNormal.init(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    // The two tensors should be different
    let mut different = false;

    match (&tensor1.data, &tensor2.data) {
        (
            rust_lm::tensor::TensorData::Cpu(storage1),
            rust_lm::tensor::TensorData::Cpu(storage2)
        ) => {
            let storage1 = storage1.read().unwrap();
            let storage2 = storage2.read().unwrap();

            for i in 0..10 {
                if (storage1.get_f32(i) - storage2.get_f32(i)).abs() > 1e-6 {
                    different = true;
                    break;
                }
            }
        }
        _ => {}
    }

    assert!(different, "Two random initializations should produce different values");
}
