use rust_lm::{Tensor, Shape, Device, DType};

#[test]
fn test_tensor_creation() {
    // Test zeros creation
    let zeros = Tensor::zeros(Shape::new(vec![2, 3]), DType::FP32, Device::Cpu).unwrap();
    assert_eq!(zeros.shape().dims(), &[2, 3]);
    assert_eq!(zeros.shape().numel(), 6);

    // Test ones creation
    let ones = Tensor::ones(Shape::new(vec![3, 4]), DType::FP32, Device::Cpu).unwrap();
    assert_eq!(ones.shape().dims(), &[3, 4]);
    assert_eq!(ones.shape().numel(), 12);

    // Test from_vec creation
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let tensor = Tensor::from_vec(data, Shape::new(vec![2, 2]), Device::Cpu).unwrap();
    assert_eq!(tensor.shape().dims(), &[2, 2]);
}

#[test]
fn test_element_wise_operations() {
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    let b = Tensor::from_vec(
        vec![5.0, 6.0, 7.0, 8.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    // Test addition
    let c = a.add(&b).unwrap();
    // Expected: [6, 8, 10, 12]

    // Test subtraction
    let d = b.sub(&a).unwrap();
    // Expected: [4, 4, 4, 4]

    // Test multiplication
    let e = a.mul(&b).unwrap();
    // Expected: [5, 12, 21, 32]

    // Test division
    let f = b.div(&a).unwrap();
    // Expected: [5, 3, 2.33, 2]
}

#[test]
fn test_matmul() {
    // 2x3 matrix
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0,
             4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    // 3x2 matrix
    let b = Tensor::from_vec(
        vec![7.0, 8.0,
             9.0, 10.0,
             11.0, 12.0],
        Shape::new(vec![3, 2]),
        Device::Cpu,
    ).unwrap();

    // Result should be 2x2
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.shape().dims(), &[2, 2]);
    // Expected result:
    // [[1*7 + 2*9 + 3*11, 1*8 + 2*10 + 3*12],
    //  [4*7 + 5*9 + 6*11, 4*8 + 5*10 + 6*12]]
    // = [[58, 64], [139, 154]]
}

#[test]
fn test_relu_activation() {
    let input = Tensor::from_vec(
        vec![-3.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    let output = input.relu().unwrap();
    // Expected: [0, 0, 0, 1, 2, 3]
}

#[test]
fn test_softmax() {
    let input = Tensor::from_vec(
        vec![1.0, 2.0, 3.0],
        Shape::new(vec![1, 3]),
        Device::Cpu,
    ).unwrap();

    let output = input.softmax(-1).unwrap();
    assert_eq!(output.shape().dims(), &[1, 3]);
    // Softmax should produce probabilities that sum to 1
}

#[test]
fn test_reductions() {
    let tensor = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    // Test sum
    let sum_all = tensor.sum(None, false).unwrap();
    assert_eq!(sum_all.shape().dims().len(), 0); // Scalar
    // Expected sum: 21

    // Test mean
    let mean_all = tensor.mean(None, false).unwrap();
    assert_eq!(mean_all.shape().dims().len(), 0); // Scalar
    // Expected mean: 3.5
}

#[test]
fn test_transpose() {
    let tensor = Tensor::from_vec(
        vec![1.0, 2.0, 3.0,
             4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    let transposed = tensor.transpose(0, 1).unwrap();
    assert_eq!(transposed.shape().dims(), &[3, 2]);
    // Expected:
    // [[1, 4],
    //  [2, 5],
    //  [3, 6]]
}

#[test]
fn test_reshape() {
    let tensor = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    // Reshape to 3x2
    let reshaped = tensor.reshape(Shape::new(vec![3, 2])).unwrap();
    assert_eq!(reshaped.shape().dims(), &[3, 2]);

    // Reshape to 1x6
    let flattened = tensor.reshape(Shape::new(vec![1, 6])).unwrap();
    assert_eq!(flattened.shape().dims(), &[1, 6]);

    // Reshape to 6x1
    let column = tensor.reshape(Shape::new(vec![6, 1])).unwrap();
    assert_eq!(column.shape().dims(), &[6, 1]);
}

#[test]
fn test_shape_mismatch_error() {
    let a = Tensor::from_vec(
        vec![1.0, 2.0],
        Shape::new(vec![2]),
        Device::Cpu,
    ).unwrap();

    let b = Tensor::from_vec(
        vec![1.0, 2.0, 3.0],
        Shape::new(vec![3]),
        Device::Cpu,
    ).unwrap();

    // This should fail due to shape mismatch
    let result = a.add(&b);
    assert!(result.is_err());
}

#[test]
fn test_invalid_reshape_error() {
    let tensor = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    // Try to reshape to incompatible shape
    let result = tensor.reshape(Shape::new(vec![3, 2]));
    assert!(result.is_err());
}