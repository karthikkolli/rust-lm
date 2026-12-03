use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rust_lm::{Tensor, Shape, Device, DType};

fn bench_tensor_creation(c: &mut Criterion) {
    c.bench_function("create_zeros_1000x1000", |b| {
        b.iter(|| {
            Tensor::zeros(
                Shape::new(vec![1000, 1000]),
                DType::FP32,
                Device::Cpu,
            )
        })
    });

    c.bench_function("create_ones_1000x1000", |b| {
        b.iter(|| {
            Tensor::ones(
                Shape::new(vec![1000, 1000]),
                DType::FP32,
                Device::Cpu,
            )
        })
    });
}

fn bench_element_wise_ops(c: &mut Criterion) {
    let size = 1000;
    let a = Tensor::ones(Shape::new(vec![size, size]), DType::FP32, Device::Cpu).unwrap();
    let b = Tensor::ones(Shape::new(vec![size, size]), DType::FP32, Device::Cpu).unwrap();

    c.bench_function("add_1000x1000", |bench| {
        bench.iter(|| {
            black_box(a.add(&b).unwrap())
        })
    });

    c.bench_function("mul_1000x1000", |bench| {
        bench.iter(|| {
            black_box(a.mul(&b).unwrap())
        })
    });
}

fn bench_matmul(c: &mut Criterion) {
    let a = Tensor::ones(Shape::new(vec![100, 200]), DType::FP32, Device::Cpu).unwrap();
    let b = Tensor::ones(Shape::new(vec![200, 150]), DType::FP32, Device::Cpu).unwrap();

    c.bench_function("matmul_100x200_200x150", |bench| {
        bench.iter(|| {
            black_box(a.matmul(&b).unwrap())
        })
    });

    let a_large = Tensor::ones(Shape::new(vec![512, 512]), DType::FP32, Device::Cpu).unwrap();
    let b_large = Tensor::ones(Shape::new(vec![512, 512]), DType::FP32, Device::Cpu).unwrap();

    c.bench_function("matmul_512x512_512x512", |bench| {
        bench.iter(|| {
            black_box(a_large.matmul(&b_large).unwrap())
        })
    });
}

fn bench_activations(c: &mut Criterion) {
    let size = 1000;
    let input = Tensor::from_vec(
        vec![1.5; size * size],
        Shape::new(vec![size, size]),
        Device::Cpu,
    ).unwrap();

    c.bench_function("relu_1000x1000", |bench| {
        bench.iter(|| {
            black_box(input.relu().unwrap())
        })
    });

    let softmax_input = Tensor::from_vec(
        vec![1.0; 1000],
        Shape::new(vec![10, 100]),
        Device::Cpu,
    ).unwrap();

    c.bench_function("softmax_10x100", |bench| {
        bench.iter(|| {
            black_box(softmax_input.softmax(-1).unwrap())
        })
    });
}

fn bench_reductions(c: &mut Criterion) {
    let size = 1000;
    let tensor = Tensor::ones(Shape::new(vec![size, size]), DType::FP32, Device::Cpu).unwrap();

    c.bench_function("sum_all_1000x1000", |bench| {
        bench.iter(|| {
            black_box(tensor.sum(None, false).unwrap())
        })
    });

    c.bench_function("mean_all_1000x1000", |bench| {
        bench.iter(|| {
            black_box(tensor.mean(None, false).unwrap())
        })
    });
}

fn bench_shape_ops(c: &mut Criterion) {
    let tensor = Tensor::ones(Shape::new(vec![1000, 1000]), DType::FP32, Device::Cpu).unwrap();

    c.bench_function("transpose_1000x1000", |bench| {
        bench.iter(|| {
            black_box(tensor.transpose(0, 1).unwrap())
        })
    });

    c.bench_function("reshape_1000x1000_to_1x1000000", |bench| {
        bench.iter(|| {
            black_box(tensor.reshape(Shape::new(vec![1, 1000000])).unwrap())
        })
    });
}

criterion_group!(
    benches,
    bench_tensor_creation,
    bench_element_wise_ops,
    bench_matmul,
    bench_activations,
    bench_reductions,
    bench_shape_ops
);

criterion_main!(benches);