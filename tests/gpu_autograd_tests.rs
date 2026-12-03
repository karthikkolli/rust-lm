#[cfg(all(feature = "cuda", feature = "cutlass"))]
mod gpu_autograd_tests {
    use rust_lm::{Tensor, Shape, Device, DType};

    const TOLERANCE: f32 = 1e-4;

    // Helper function to get tensor values as vec
    fn tensor_to_vec_f32(tensor: &Tensor) -> Vec<f32> {
        match &tensor.data {
            rust_lm::tensor::TensorData::Cpu(storage) => {
                let storage = storage.read().unwrap();
                (0..tensor.shape().numel())
                    .map(|i| storage.get_f32(i))
                    .collect()
            }
            #[cfg(feature = "cuda")]
            rust_lm::tensor::TensorData::Cuda(storage) => {
                storage.read().unwrap().to_host_vec().unwrap()
            }
        }
    }

    fn assert_tensors_close(a: &Tensor, b: &Tensor, tolerance: f32) {
        assert_eq!(a.shape(), b.shape(), "Shapes must match");

        // Transfer to CPU if needed
        let a_cpu = if matches!(a.device(), Device::Cuda(_)) {
            a.cpu().unwrap()
        } else {
            a.clone()
        };

        let b_cpu = if matches!(b.device(), Device::Cuda(_)) {
            b.cpu().unwrap()
        } else {
            b.clone()
        };

        // Get values
        let a_vals = tensor_to_vec_f32(&a_cpu);
        let b_vals = tensor_to_vec_f32(&b_cpu);

        // Compare values
        for i in 0..a.shape().numel() {
            let a_val = a_vals[i];
            let b_val = b_vals[i];
            let diff = (a_val - b_val).abs();
            assert!(
                diff < tolerance,
                "Values differ at index {}: {} vs {} (diff: {})",
                i, a_val, b_val, diff
            );
        }
    }

    // ========== Element-wise Operations Tests ==========

    #[test]
    fn test_gpu_add() {
        let a_cpu = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], Shape::new(vec![4]), Device::Cpu).unwrap();
        let b_cpu = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], Shape::new(vec![4]), Device::Cpu).unwrap();

        let a_gpu = a_cpu.cuda(0).unwrap();
        let b_gpu = b_cpu.cuda(0).unwrap();

        let result_cpu = a_cpu.add(&b_cpu).unwrap();
        let result_gpu = a_gpu.add(&b_gpu).unwrap();

        assert_tensors_close(&result_cpu, &result_gpu, TOLERANCE);
    }

    #[test]
    fn test_gpu_sub() {
        let a_cpu = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], Shape::new(vec![4]), Device::Cpu).unwrap();
        let b_cpu = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], Shape::new(vec![4]), Device::Cpu).unwrap();

        let a_gpu = a_cpu.cuda(0).unwrap();
        let b_gpu = b_cpu.cuda(0).unwrap();

        let result_cpu = a_cpu.sub(&b_cpu).unwrap();
        let result_gpu = a_gpu.sub(&b_gpu).unwrap();

        assert_tensors_close(&result_cpu, &result_gpu, TOLERANCE);
    }

    #[test]
    fn test_gpu_mul() {
        let a_cpu = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], Shape::new(vec![4]), Device::Cpu).unwrap();
        let b_cpu = Tensor::from_vec(vec![2.0, 3.0, 4.0, 5.0], Shape::new(vec![4]), Device::Cpu).unwrap();

        let a_gpu = a_cpu.cuda(0).unwrap();
        let b_gpu = b_cpu.cuda(0).unwrap();

        let result_cpu = a_cpu.mul(&b_cpu).unwrap();
        let result_gpu = a_gpu.mul(&b_gpu).unwrap();

        assert_tensors_close(&result_cpu, &result_gpu, TOLERANCE);
    }

    #[test]
    fn test_gpu_div() {
        let a_cpu = Tensor::from_vec(vec![8.0, 12.0, 16.0, 20.0], Shape::new(vec![4]), Device::Cpu).unwrap();
        let b_cpu = Tensor::from_vec(vec![2.0, 3.0, 4.0, 5.0], Shape::new(vec![4]), Device::Cpu).unwrap();

        let a_gpu = a_cpu.cuda(0).unwrap();
        let b_gpu = b_cpu.cuda(0).unwrap();

        let result_cpu = a_cpu.div(&b_cpu).unwrap();
        let result_gpu = a_gpu.div(&b_gpu).unwrap();

        assert_tensors_close(&result_cpu, &result_gpu, TOLERANCE);
    }

    // ========== Activation Tests ==========

    #[test]
    fn test_gpu_relu_forward() {
        let input_cpu = Tensor::from_vec(vec![-2.0, -1.0, 0.0, 1.0, 2.0], Shape::new(vec![5]), Device::Cpu).unwrap();
        let input_gpu = input_cpu.cuda(0).unwrap();

        let result_cpu = input_cpu.relu().unwrap();
        let result_gpu = input_gpu.relu().unwrap();

        assert_tensors_close(&result_cpu, &result_gpu, TOLERANCE);
    }

    #[test]
    fn test_gpu_gelu_forward() {
        let input_cpu = Tensor::from_vec(vec![-2.0, -1.0, 0.0, 1.0, 2.0], Shape::new(vec![5]), Device::Cpu).unwrap();
        let input_gpu = input_cpu.cuda(0).unwrap();

        let result_cpu = input_cpu.gelu().unwrap();
        let result_gpu = input_gpu.gelu().unwrap();

        assert_tensors_close(&result_cpu, &result_gpu, 1e-3); // Slightly higher tolerance for GELU
    }

    #[test]
    fn test_gpu_silu_forward() {
        let input_cpu = Tensor::from_vec(vec![-2.0, -1.0, 0.0, 1.0, 2.0], Shape::new(vec![5]), Device::Cpu).unwrap();
        let input_gpu = input_cpu.cuda(0).unwrap();

        let result_cpu = input_cpu.silu().unwrap();
        let result_gpu = input_gpu.silu().unwrap();

        assert_tensors_close(&result_cpu, &result_gpu, 1e-3);
    }

    // ========== Reduction Tests ==========

    #[test]
    fn test_gpu_sum() {
        let input_cpu = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], Shape::new(vec![5]), Device::Cpu).unwrap();
        let input_gpu = input_cpu.cuda(0).unwrap();

        let result_cpu = input_cpu.sum(None, false).unwrap();
        let result_gpu = input_gpu.sum(None, false).unwrap();

        assert_tensors_close(&result_cpu, &result_gpu, TOLERANCE);
    }

    #[test]
    fn test_gpu_mean() {
        let input_cpu = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], Shape::new(vec![5]), Device::Cpu).unwrap();
        let input_gpu = input_cpu.cuda(0).unwrap();

        let result_cpu = input_cpu.mean(None, false).unwrap();
        let result_gpu = input_gpu.mean(None, false).unwrap();

        assert_tensors_close(&result_cpu, &result_gpu, TOLERANCE);
    }

    #[test]
    fn test_gpu_sum_large_tensor() {
        // Test with larger tensor to stress reduction kernel
        let data: Vec<f32> = (0..10000).map(|i| (i as f32) / 100.0).collect();
        let input_cpu = Tensor::from_vec(data.clone(), Shape::new(vec![10000]), Device::Cpu).unwrap();
        let input_gpu = input_cpu.cuda(0).unwrap();

        let result_cpu = input_cpu.sum(None, false).unwrap();
        let result_gpu = input_gpu.sum(None, false).unwrap();

        assert_tensors_close(&result_cpu, &result_gpu, 0.05); // Higher tolerance for large reduction (accumulation errors)
    }

    // ========== Autograd Backward Tests ==========

    #[test]
    fn test_gpu_relu_backward() {
        // Create input with gradient tracking
        let input_cpu = Tensor::from_vec(
            vec![-2.0, -1.0, 0.0, 1.0, 2.0],
            Shape::new(vec![5]),
            Device::Cpu
        ).unwrap().with_requires_grad(true);

        let input_gpu = input_cpu.cuda(0).unwrap().with_requires_grad(true);

        // Forward pass
        let mut output_cpu = input_cpu.relu().unwrap();
        let mut output_gpu = input_gpu.relu().unwrap();

        // Backward pass
        output_cpu.backward().unwrap();
        output_gpu.backward().unwrap();

        // Compare gradients
        let grad_cpu = input_cpu.grad().unwrap();
        let grad_gpu = input_gpu.grad().unwrap();

        assert_tensors_close(&grad_cpu, &grad_gpu, TOLERANCE);
    }

    #[test]
    fn test_gpu_gelu_backward() {
        let input_cpu = Tensor::from_vec(
            vec![-2.0, -1.0, 0.0, 1.0, 2.0],
            Shape::new(vec![5]),
            Device::Cpu
        ).unwrap().with_requires_grad(true);

        let input_gpu = input_cpu.cuda(0).unwrap().with_requires_grad(true);

        let mut output_cpu = input_cpu.gelu().unwrap();
        let mut output_gpu = input_gpu.gelu().unwrap();

        output_cpu.backward().unwrap();
        output_gpu.backward().unwrap();

        let grad_cpu = input_cpu.grad().unwrap();
        let grad_gpu = input_gpu.grad().unwrap();

        assert_tensors_close(&grad_cpu, &grad_gpu, 1e-3);
    }

    #[test]
    fn test_gpu_silu_backward() {
        let input_cpu = Tensor::from_vec(
            vec![-2.0, -1.0, 0.0, 1.0, 2.0],
            Shape::new(vec![5]),
            Device::Cpu
        ).unwrap().with_requires_grad(true);

        let input_gpu = input_cpu.cuda(0).unwrap().with_requires_grad(true);

        let mut output_cpu = input_cpu.silu().unwrap();
        let mut output_gpu = input_gpu.silu().unwrap();

        output_cpu.backward().unwrap();
        output_gpu.backward().unwrap();

        let grad_cpu = input_cpu.grad().unwrap();
        let grad_gpu = input_gpu.grad().unwrap();

        assert_tensors_close(&grad_cpu, &grad_gpu, 1e-3);
    }

    #[test]
    fn test_gpu_add_backward() {
        let a_cpu = Tensor::from_vec(vec![1.0, 2.0, 3.0], Shape::new(vec![3]), Device::Cpu)
            .unwrap().with_requires_grad(true);
        let b_cpu = Tensor::from_vec(vec![4.0, 5.0, 6.0], Shape::new(vec![3]), Device::Cpu)
            .unwrap().with_requires_grad(true);

        let a_gpu = a_cpu.cuda(0).unwrap().with_requires_grad(true);
        let b_gpu = b_cpu.cuda(0).unwrap().with_requires_grad(true);

        let mut output_cpu = a_cpu.add(&b_cpu).unwrap();
        let mut output_gpu = a_gpu.add(&b_gpu).unwrap();

        output_cpu.backward().unwrap();
        output_gpu.backward().unwrap();

        let grad_a_cpu = a_cpu.grad().unwrap();
        let grad_a_gpu = a_gpu.grad().unwrap();
        let grad_b_cpu = b_cpu.grad().unwrap();
        let grad_b_gpu = b_gpu.grad().unwrap();

        assert_tensors_close(&grad_a_cpu, &grad_a_gpu, TOLERANCE);
        assert_tensors_close(&grad_b_cpu, &grad_b_gpu, TOLERANCE);
    }

    #[test]
    fn test_gpu_mul_backward() {
        let a_cpu = Tensor::from_vec(vec![2.0, 3.0, 4.0], Shape::new(vec![3]), Device::Cpu)
            .unwrap().with_requires_grad(true);
        let b_cpu = Tensor::from_vec(vec![5.0, 6.0, 7.0], Shape::new(vec![3]), Device::Cpu)
            .unwrap().with_requires_grad(true);

        let a_gpu = a_cpu.cuda(0).unwrap().with_requires_grad(true);
        let b_gpu = b_cpu.cuda(0).unwrap().with_requires_grad(true);

        let mut output_cpu = a_cpu.mul(&b_cpu).unwrap();
        let mut output_gpu = a_gpu.mul(&b_gpu).unwrap();

        output_cpu.backward().unwrap();
        output_gpu.backward().unwrap();

        let grad_a_cpu = a_cpu.grad().unwrap();
        let grad_a_gpu = a_gpu.grad().unwrap();
        let grad_b_cpu = b_cpu.grad().unwrap();
        let grad_b_gpu = b_gpu.grad().unwrap();

        assert_tensors_close(&grad_a_cpu, &grad_a_gpu, TOLERANCE);
        assert_tensors_close(&grad_b_cpu, &grad_b_gpu, TOLERANCE);
    }

    #[test]
    fn test_gpu_sum_backward() {
        let input_cpu = Tensor::from_vec(
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            Shape::new(vec![5]),
            Device::Cpu
        ).unwrap().with_requires_grad(true);

        let input_gpu = input_cpu.cuda(0).unwrap().with_requires_grad(true);

        let mut output_cpu = input_cpu.sum(None, false).unwrap();
        let mut output_gpu = input_gpu.sum(None, false).unwrap();

        output_cpu.backward().unwrap();
        output_gpu.backward().unwrap();

        let grad_cpu = input_cpu.grad().unwrap();
        let grad_gpu = input_gpu.grad().unwrap();

        assert_tensors_close(&grad_cpu, &grad_gpu, TOLERANCE);
    }

    #[test]
    fn test_gpu_mean_backward() {
        let input_cpu = Tensor::from_vec(
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            Shape::new(vec![5]),
            Device::Cpu
        ).unwrap().with_requires_grad(true);

        let input_gpu = input_cpu.cuda(0).unwrap().with_requires_grad(true);

        let mut output_cpu = input_cpu.mean(None, false).unwrap();
        let mut output_gpu = input_gpu.mean(None, false).unwrap();

        output_cpu.backward().unwrap();
        output_gpu.backward().unwrap();

        let grad_cpu = input_cpu.grad().unwrap();
        let grad_gpu = input_gpu.grad().unwrap();

        assert_tensors_close(&grad_cpu, &grad_gpu, TOLERANCE);
    }

    // ========== Complex Computation Graph Tests ==========

    #[test]
    fn test_gpu_complex_graph() {
        // y = relu(a * b + c)
        let a_cpu = Tensor::from_vec(vec![1.0, 2.0, 3.0], Shape::new(vec![3]), Device::Cpu)
            .unwrap().with_requires_grad(true);
        let b_cpu = Tensor::from_vec(vec![2.0, 3.0, 4.0], Shape::new(vec![3]), Device::Cpu)
            .unwrap().with_requires_grad(true);
        let c_cpu = Tensor::from_vec(vec![-5.0, 1.0, 2.0], Shape::new(vec![3]), Device::Cpu)
            .unwrap().with_requires_grad(true);

        let a_gpu = a_cpu.cuda(0).unwrap().with_requires_grad(true);
        let b_gpu = b_cpu.cuda(0).unwrap().with_requires_grad(true);
        let c_gpu = c_cpu.cuda(0).unwrap().with_requires_grad(true);

        // CPU forward
        let mul_cpu = a_cpu.mul(&b_cpu).unwrap();
        let add_cpu = mul_cpu.add(&c_cpu).unwrap();
        let mut output_cpu = add_cpu.relu().unwrap();

        // GPU forward
        let mul_gpu = a_gpu.mul(&b_gpu).unwrap();
        let add_gpu = mul_gpu.add(&c_gpu).unwrap();
        let mut output_gpu = add_gpu.relu().unwrap();

        // Compare forward pass
        assert_tensors_close(&output_cpu, &output_gpu, TOLERANCE);

        // Backward pass
        output_cpu.backward().unwrap();
        output_gpu.backward().unwrap();

        // Compare gradients
        assert_tensors_close(&a_cpu.grad().unwrap(), &a_gpu.grad().unwrap(), TOLERANCE);
        assert_tensors_close(&b_cpu.grad().unwrap(), &b_gpu.grad().unwrap(), TOLERANCE);
        assert_tensors_close(&c_cpu.grad().unwrap(), &c_gpu.grad().unwrap(), TOLERANCE);
    }

    #[test]
    fn test_gpu_deep_graph() {
        // y = gelu(silu(relu(x)))
        let input_cpu = Tensor::from_vec(
            vec![-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
            Shape::new(vec![7]),
            Device::Cpu
        ).unwrap().with_requires_grad(true);

        let input_gpu = input_cpu.cuda(0).unwrap().with_requires_grad(true);

        // CPU forward
        let relu_cpu = input_cpu.relu().unwrap();
        let silu_cpu = relu_cpu.silu().unwrap();
        let mut output_cpu = silu_cpu.gelu().unwrap();

        // GPU forward
        let relu_gpu = input_gpu.relu().unwrap();
        let silu_gpu = relu_gpu.silu().unwrap();
        let mut output_gpu = silu_gpu.gelu().unwrap();

        assert_tensors_close(&output_cpu, &output_gpu, 1e-3);

        // Backward
        output_cpu.backward().unwrap();
        output_gpu.backward().unwrap();

        let grad_cpu = input_cpu.grad().unwrap();
        let grad_gpu = input_gpu.grad().unwrap();

        assert_tensors_close(&grad_cpu, &grad_gpu, 1e-3);
    }

    // ========== Performance/Stress Tests ==========

    #[test]
    fn test_gpu_large_tensor_operations() {
        // Test with larger tensors (1M elements)
        let size = 1_000_000;
        let data: Vec<f32> = (0..size).map(|i| (i as f32) / 1000.0).collect();

        let input_cpu = Tensor::from_vec(data.clone(), Shape::new(vec![size]), Device::Cpu).unwrap();
        let input_gpu = input_cpu.cuda(0).unwrap();

        // Test element-wise ops
        let result_cpu = input_cpu.add(&input_cpu).unwrap();
        let result_gpu = input_gpu.add(&input_gpu).unwrap();

        assert_tensors_close(&result_cpu, &result_gpu, 1e-3);

        // Test activation
        let relu_cpu = input_cpu.relu().unwrap();
        let relu_gpu = input_gpu.relu().unwrap();

        assert_tensors_close(&relu_cpu, &relu_gpu, 1e-3);
    }

    #[test]
    fn test_gpu_gradient_accumulation() {
        let mut x_cpu = Tensor::from_vec(vec![1.0, 2.0, 3.0], Shape::new(vec![3]), Device::Cpu)
            .unwrap().with_requires_grad(true);
        let mut x_gpu = x_cpu.cuda(0).unwrap().with_requires_grad(true);

        // Multiple backward passes
        for _ in 0..3 {
            let mut y_cpu = x_cpu.mul(&x_cpu).unwrap();
            let mut y_gpu = x_gpu.mul(&x_gpu).unwrap();

            y_cpu.backward().unwrap();
            y_gpu.backward().unwrap();
        }

        // Gradients should accumulate
        let grad_cpu = x_cpu.grad().unwrap();
        let grad_gpu = x_gpu.grad().unwrap();

        assert_tensors_close(&grad_cpu, &grad_gpu, TOLERANCE);
    }

    #[test]
    fn test_gpu_zero_grad() {
        let mut x_cpu = Tensor::from_vec(vec![1.0, 2.0, 3.0], Shape::new(vec![3]), Device::Cpu)
            .unwrap().with_requires_grad(true);
        let mut x_gpu = x_cpu.cuda(0).unwrap().with_requires_grad(true);

        // Forward + backward
        let mut y_cpu = x_cpu.mul(&x_cpu).unwrap();
        let mut y_gpu = x_gpu.mul(&x_gpu).unwrap();

        y_cpu.backward().unwrap();
        y_gpu.backward().unwrap();

        // Zero gradients
        x_cpu.zero_grad();
        x_gpu.zero_grad();

        // Forward + backward again
        let mut y2_cpu = x_cpu.add(&x_cpu).unwrap();
        let mut y2_gpu = x_gpu.add(&x_gpu).unwrap();

        y2_cpu.backward().unwrap();
        y2_gpu.backward().unwrap();

        let grad_cpu = x_cpu.grad().unwrap();
        let grad_gpu = x_gpu.grad().unwrap();

        assert_tensors_close(&grad_cpu, &grad_gpu, TOLERANCE);
    }
}
