//! Quantization and scaling module
//!
//! Implements various quantization strategies used in production ML frameworks:
//! - Symmetric (AbsMax) and Asymmetric (Min-Max) quantization
//! - Per-tensor, per-channel, and block-wise granularity
//! - Special formats like NF4 (Normal Float 4-bit)

use crate::dtype::DType;
use crate::tensor::{Tensor, TensorData};
use crate::storage::Storage;
use crate::Shape;
use std::sync::{Arc, RwLock};
use std::sync::atomic::{Ordering, AtomicU64};
use crate::tensor::TENSOR_ID_COUNTER;

/// Quantization scaling methods
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalingMethod {
    /// Symmetric quantization using absolute maximum
    AbsMax,
    /// Asymmetric quantization using min-max with zero point
    MinMax,
    /// Normal Float quantization (optimal for normally distributed weights)
    NormalFloat,
}

/// Quantization granularity
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Granularity {
    /// One scale for entire tensor
    PerTensor,
    /// One scale per channel (axis 0)
    PerChannel,
    /// One scale per block of N elements
    PerBlock(usize),
}

/// Quantization parameters with compile-time scale dtype
#[derive(Debug, Clone)]
pub struct QuantizationParams<SD: crate::typed_tensor::StaticDType = crate::typed_tensor::F32> {
    /// Scaling factor(s) (stored as f32, interpreted as SD)
    pub scale: Vec<f32>,
    /// Zero point(s) for asymmetric quantization
    pub zero_point: Option<Vec<f32>>,
    /// Method used for quantization
    pub method: ScalingMethod,
    /// Granularity of quantization
    pub granularity: Granularity,
    /// Scale dtype marker (compile-time type-safe!)
    _scale_dtype: std::marker::PhantomData<SD>,
}

impl<SD: crate::typed_tensor::StaticDType> QuantizationParams<SD> {
    /// Create new quantization parameters
    pub fn new(
        scale: Vec<f32>,
        zero_point: Option<Vec<f32>>,
        method: ScalingMethod,
        granularity: Granularity,
    ) -> Self {
        QuantizationParams {
            scale,
            zero_point,
            method,
            granularity,
            _scale_dtype: std::marker::PhantomData,
        }
    }

    /// Get the scale dtype (for runtime inspection)
    pub fn scale_dtype(&self) -> DType {
        SD::dtype()
    }
}

/// Quantizer for tensor operations
pub struct Quantizer;

impl Quantizer {
    /// Compute scale factor using AbsMax method
    fn compute_absmax_scale(values: &[f32], target_dtype: DType) -> f32 {
        let abs_max = values.iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);

        if abs_max == 0.0 {
            return 1.0;
        }

        // Determine the quantized range based on dtype
        let max_val = match target_dtype {
            DType::I8 => 127.0,
            DType::U8 => 255.0,
            DType::FP8E5M2 | DType::FP8E4M3 => {
                // FP8 has its own range, use format-specific max
                if let Some(format) = target_dtype.float_format() {
                    2.0_f32.powi(format.max_exponent()) * (1.0 + (1.0 - 2.0_f32.powi(-(format.mantissa_bits as i32))))
                } else {
                    127.0
                }
            }
            DType::FP4E2M1 => 3.0,  // FP4 has very limited range
            _ => 127.0,
        };

        max_val / abs_max
    }

    /// Compute scale and zero point using Min-Max method
    fn compute_minmax_params(values: &[f32], target_dtype: DType) -> (f32, f32) {
        let min_val = values.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        let max_val = values.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

        if min_val == max_val {
            return (1.0, 0.0);
        }

        // Determine the quantized range
        let (q_min, q_max) = match target_dtype {
            DType::I8 => (-128.0, 127.0),
            DType::U8 => (0.0, 255.0),
            DType::I16 => (-32768.0, 32767.0),
            DType::U16 => (0.0, 65535.0),
            _ => (-127.0, 127.0),
        };

        let scale = (q_max - q_min) / (max_val - min_val);
        let zero_point = (q_min - min_val * scale).round();

        (scale, zero_point)
    }

    /// NF4 (Normal Float 4-bit) quantization bins
    /// These are the optimal quantization levels for normally distributed data
    const NF4_LEVELS: [f32; 16] = [
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
        0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
    ];

    /// Quantize to NF4 format
    fn quantize_nf4(value: f32, scale: f32) -> u8 {
        let normalized = value / scale;

        // Find closest NF4 level
        let mut best_idx = 0;
        let mut best_dist = (normalized - Self::NF4_LEVELS[0]).abs();

        for (idx, &level) in Self::NF4_LEVELS.iter().enumerate().skip(1) {
            let dist = (normalized - level).abs();
            if dist < best_dist {
                best_dist = dist;
                best_idx = idx;
            }
        }

        best_idx as u8
    }

    /// Dequantize from NF4 format
    fn dequantize_nf4(quantized: u8, scale: f32) -> f32 {
        if quantized < 16 {
            Self::NF4_LEVELS[quantized as usize] * scale
        } else {
            0.0
        }
    }

    /// Quantize a tensor with specified parameters
    ///
    /// # Type Parameters
    /// * `SD` - Scale dtype (e.g., F32, FP8E4M3) - compile-time type-safe!
    pub fn quantize_tensor<SD: crate::typed_tensor::StaticDType>(
        tensor: &Tensor,
        target_dtype: DType,
        method: ScalingMethod,
        granularity: Granularity,
    ) -> crate::Result<(Tensor, QuantizationParams<SD>)> {
        // Only support CPU tensors for now
        if tensor.device() != &crate::Device::Cpu {
            return Err(crate::Error::UnsupportedOperation(
                "Quantization only supported on CPU".into()
            ));
        }

        let shape = tensor.shape().clone();
        let num_elements = shape.numel();

        // Extract values
        let mut values = Vec::with_capacity(num_elements);
        for i in 0..num_elements {
            values.push(tensor.get_value(i)?);
        }

        // Compute quantization parameters based on granularity
        let (scales, zero_points) = match granularity {
            Granularity::PerTensor => {
                // Single scale for entire tensor
                let (scale, zp) = match method {
                    ScalingMethod::AbsMax => {
                        let scale = Self::compute_absmax_scale(&values, target_dtype);
                        (vec![scale], None)
                    }
                    ScalingMethod::MinMax => {
                        let (scale, zero_point) = Self::compute_minmax_params(&values, target_dtype);
                        (vec![scale], Some(vec![zero_point]))
                    }
                    ScalingMethod::NormalFloat => {
                        // For NF4, use absmax scaling
                        let scale = Self::compute_absmax_scale(&values, target_dtype);
                        (vec![scale], None)
                    }
                };
                (scale, zp)
            }
            Granularity::PerChannel => {
                // One scale per channel (first dimension)
                if shape.rank() == 0 {
                    return Err(crate::Error::InvalidShape(
                        "Cannot use per-channel quantization on scalar".into()
                    ));
                }

                let channels = shape.dims()[0];
                let elements_per_channel = num_elements / channels;
                let mut scales = Vec::with_capacity(channels);
                let mut zero_points = if method == ScalingMethod::MinMax {
                    Some(Vec::with_capacity(channels))
                } else {
                    None
                };

                for ch in 0..channels {
                    let channel_values = &values[ch * elements_per_channel..(ch + 1) * elements_per_channel];
                    match method {
                        ScalingMethod::AbsMax | ScalingMethod::NormalFloat => {
                            scales.push(Self::compute_absmax_scale(channel_values, target_dtype));
                        }
                        ScalingMethod::MinMax => {
                            let (scale, zp) = Self::compute_minmax_params(channel_values, target_dtype);
                            scales.push(scale);
                            zero_points.as_mut().unwrap().push(zp);
                        }
                    }
                }
                (scales, zero_points)
            }
            Granularity::PerBlock(block_size) => {
                // One scale per block of elements
                let num_blocks = (num_elements + block_size - 1) / block_size;
                let mut scales = Vec::with_capacity(num_blocks);
                let mut zero_points = if method == ScalingMethod::MinMax {
                    Some(Vec::with_capacity(num_blocks))
                } else {
                    None
                };

                for block_idx in 0..num_blocks {
                    let start = block_idx * block_size;
                    let end = ((block_idx + 1) * block_size).min(num_elements);
                    let block_values = &values[start..end];

                    match method {
                        ScalingMethod::AbsMax | ScalingMethod::NormalFloat => {
                            scales.push(Self::compute_absmax_scale(block_values, target_dtype));
                        }
                        ScalingMethod::MinMax => {
                            let (scale, zp) = Self::compute_minmax_params(block_values, target_dtype);
                            scales.push(scale);
                            zero_points.as_mut().unwrap().push(zp);
                        }
                    }
                }
                (scales, zero_points)
            }
        };

        // Create quantized tensor
        let mut quantized_storage = Storage::new(target_dtype, num_elements);

        // Quantize values
        match method {
            ScalingMethod::NormalFloat if target_dtype == DType::FP4E2M1 => {
                // Special NF4 quantization
                for (i, &value) in values.iter().enumerate() {
                    let scale_idx = match granularity {
                        Granularity::PerTensor => 0,
                        Granularity::PerChannel => i / (num_elements / shape.dims()[0]),
                        Granularity::PerBlock(bs) => i / bs,
                    };
                    let quantized = Self::quantize_nf4(value, scales[scale_idx]);
                    // For FP4, store the quantized index as a float value
                    quantized_storage.set_f32(i, quantized as f32);
                }
            }
            _ => {
                // Standard quantization
                for (i, &value) in values.iter().enumerate() {
                    let scale_idx = match granularity {
                        Granularity::PerTensor => 0,
                        Granularity::PerChannel => i / (num_elements / shape.dims()[0]),
                        Granularity::PerBlock(bs) => i / bs,
                    };

                    let quantized_val = if let Some(ref zps) = zero_points {
                        // Asymmetric quantization
                        (value * scales[scale_idx] + zps[scale_idx]).round()
                    } else {
                        // Symmetric quantization
                        (value * scales[scale_idx]).round()
                    };

                    if target_dtype.is_float() {
                        quantized_storage.set_f32(i, quantized_val);
                    } else {
                        quantized_storage.set_i64(i, quantized_val as i64);
                    }
                }
            }
        }

        let quantized_tensor = Tensor::from_storage(
            Arc::new(RwLock::new(quantized_storage)),
            shape,
            target_dtype,
            tensor.device().clone(),
        )?;

        let params = QuantizationParams::new(scales, zero_points, method, granularity);

        Ok((quantized_tensor, params))
    }

    /// Dequantize a tensor using provided parameters
    pub fn dequantize_tensor<SD: crate::typed_tensor::StaticDType>(
        quantized: &Tensor,
        params: &QuantizationParams<SD>,
        target_dtype: DType,
    ) -> crate::Result<Tensor> {
        let shape = quantized.shape().clone();
        let num_elements = shape.numel();

        let mut dequantized_storage = Storage::new(target_dtype, num_elements);

        for i in 0..num_elements {
            let scale_idx = match params.granularity {
                Granularity::PerTensor => 0,
                Granularity::PerChannel => i / (num_elements / shape.dims()[0]),
                Granularity::PerBlock(bs) => i / bs,
            };

            let dequantized_val = match params.method {
                ScalingMethod::NormalFloat if quantized.dtype() == DType::FP4E2M1 => {
                    let quantized_val = quantized.get_value(i)? as u8;
                    Self::dequantize_nf4(quantized_val, params.scale[scale_idx])
                }
                _ => {
                    let quantized_val = quantized.get_value(i)?;
                    if let Some(ref zps) = params.zero_point {
                        // Asymmetric dequantization
                        (quantized_val - zps[scale_idx]) / params.scale[scale_idx]
                    } else {
                        // Symmetric dequantization
                        quantized_val / params.scale[scale_idx]
                    }
                }
            };

            dequantized_storage.set_f32(i, dequantized_val);
        }

        Tensor::from_storage(
            Arc::new(RwLock::new(dequantized_storage)),
            shape,
            target_dtype,
            quantized.device().clone(),
        )
    }

    /// Double quantization: quantize the quantization scales themselves
    /// This is used in QLoRA to save additional memory
    pub fn double_quantize(scales: &[f32], block_size: usize) -> (Vec<u8>, Vec<f32>) {
        let num_blocks = (scales.len() + block_size - 1) / block_size;
        let mut second_level_scales = Vec::with_capacity(num_blocks);
        let mut quantized_scales = Vec::with_capacity(scales.len());

        for block_idx in 0..num_blocks {
            let start = block_idx * block_size;
            let end = ((block_idx + 1) * block_size).min(scales.len());
            let block_scales = &scales[start..end];

            // Find scale for this block of scales
            let block_absmax = block_scales.iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);

            let second_scale = if block_absmax > 0.0 {
                255.0 / block_absmax
            } else {
                1.0
            };

            second_level_scales.push(second_scale);

            // Quantize the scales in this block
            for &scale in block_scales {
                let quantized = (scale * second_scale).round().clamp(0.0, 255.0) as u8;
                quantized_scales.push(quantized);
            }
        }

        (quantized_scales, second_level_scales)
    }
}

impl Tensor {
    /// Create tensor from storage (internal use)
    pub(crate) fn from_storage(
        storage: Arc<RwLock<Storage>>,
        shape: Shape,
        dtype: DType,
        device: crate::Device,
    ) -> crate::Result<Self> {
        let strides = Self::compute_strides(&shape);
        Ok(Tensor {
            id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
            data: TensorData::Cpu(storage),
            shape,
            dtype,
            device,
            offset: 0,
            strides,
            grad: Arc::new(RwLock::new(None)),
            grad_fn: Arc::new(RwLock::new(None)),
            requires_grad: false,
            version: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Quantize this tensor with compile-time scale dtype
    ///
    /// # Type Parameters
    /// * `SD` - Scale dtype (e.g., F32, FP8E4M3) - type-safe at compile time!
    ///
    /// # Arguments
    /// * `target_dtype` - Target dtype for quantized values (e.g., I8, FP4E2M1)
    /// * `method` - Quantization method (AbsMax, MinMax, NormalFloat)
    /// * `granularity` - Granularity (PerTensor, PerChannel, PerBlock)
    ///
    /// # Example
    /// ```ignore
    /// use rust_lm::typed_tensor::F32;
    /// let (q, params) = tensor.quantize::<F32>(DType::I8, ...)?;
    /// // params is QuantizationParams<F32> - type-safe!
    /// ```
    pub fn quantize<SD: crate::typed_tensor::StaticDType>(
        &self,
        target_dtype: DType,
        method: ScalingMethod,
        granularity: Granularity,
    ) -> crate::Result<(Tensor, QuantizationParams<SD>)> {
        Quantizer::quantize_tensor::<SD>(self, target_dtype, method, granularity)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    #[test]
    fn test_absmax_quantization() {
        let tensor = Tensor::from_vec(
            vec![-1.5, -0.5, 0.0, 0.5, 1.0, 1.5],
            Shape::new(vec![2, 3]),
            Device::Cpu,
        ).unwrap();

        use crate::typed_tensor::F32;

        let (quantized, params) = tensor.quantize::<F32>(
            DType::I8,
            ScalingMethod::AbsMax,
            Granularity::PerTensor,
        ).unwrap();

        assert_eq!(params.scale.len(), 1);
        assert_eq!(params.scale_dtype(), DType::FP32);  // Type-safe!
        assert!(params.zero_point.is_none());
        assert_eq!(quantized.dtype(), DType::I8);

        // Dequantize and check values are approximately preserved
        let dequantized = Quantizer::dequantize_tensor(
            &quantized,
            &params,
            DType::FP32,
        ).unwrap();

        for i in 0..6 {
            let original = tensor.get_value(i).unwrap();
            let recovered = dequantized.get_value(i).unwrap();
            assert!((original - recovered).abs() < 0.02);
        }
    }

    #[test]
    fn test_minmax_quantization() {
        let tensor = Tensor::from_vec(
            vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5],  // All positive values
            Shape::new(vec![6]),
            Device::Cpu,
        ).unwrap();

        use crate::typed_tensor::F32;

        let (quantized, params) = tensor.quantize::<F32>(
            DType::U8,
            ScalingMethod::MinMax,
            Granularity::PerTensor,
        ).unwrap();

        assert_eq!(params.scale.len(), 1);
        assert_eq!(params.scale_dtype(), DType::FP32);  // Type-safe!
        assert!(params.zero_point.is_some());
        assert_eq!(quantized.dtype(), DType::U8);
    }

    #[test]
    fn test_per_channel_quantization() {
        let tensor = Tensor::from_vec(
            vec![0.1, 0.2, 0.3,   // Channel 0: small values
                 10.0, 20.0, 30.0], // Channel 1: large values
            Shape::new(vec![2, 3]),
            Device::Cpu,
        ).unwrap();

        use crate::typed_tensor::F32;

        let (quantized, params) = tensor.quantize::<F32>(
            DType::I8,
            ScalingMethod::AbsMax,
            Granularity::PerChannel,
        ).unwrap();

        assert_eq!(params.scale.len(), 2);  // One scale per channel
        assert_eq!(params.scale_dtype(), DType::FP32);  // Type-safe!
        // Channel 1 should have a smaller scale (larger divisor) due to larger values
        assert!(params.scale[1] < params.scale[0]);
    }

    #[test]
    fn test_block_wise_quantization() {
        let tensor = Tensor::from_vec(
            vec![0.1, 0.2, 10.0, 20.0, 0.3, 0.4],
            Shape::new(vec![6]),
            Device::Cpu,
        ).unwrap();

        use crate::typed_tensor::F32;

        let (quantized, params) = tensor.quantize::<F32>(
            DType::I8,
            ScalingMethod::AbsMax,
            Granularity::PerBlock(2),  // 2 elements per block
        ).unwrap();

        assert_eq!(params.scale.len(), 3);  // 6 elements / 2 per block = 3 blocks
        assert_eq!(params.scale_dtype(), DType::FP32);  // Type-safe!
    }

    #[test]
    fn test_double_quantization() {
        let scales = vec![0.1, 0.2, 10.0, 20.0, 0.3, 0.4];
        let (quantized_scales, second_level_scales) = Quantizer::double_quantize(&scales, 2);

        assert_eq!(quantized_scales.len(), scales.len());
        assert_eq!(second_level_scales.len(), 3);  // 6 scales / 2 per block = 3
    }
}