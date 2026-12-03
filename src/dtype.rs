//! Data type module with support for various floating-point formats
//!
//! This module provides comprehensive support for different floating-point
//! representations including standard IEEE formats and custom low-precision formats.

use std::fmt;

/// Floating-point format specification
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatFormat {
    /// Total bits for the format
    pub bits: u8,
    /// Number of exponent bits
    pub exponent_bits: u8,
    /// Number of mantissa/significand bits (excluding implicit bit for normalized numbers)
    pub mantissa_bits: u8,
    /// Exponent bias
    pub exponent_bias: i32,
    /// Whether this format has an implicit leading 1 for normalized numbers
    pub has_implicit_bit: bool,
    /// Whether to use IEEE standard special values (inf, nan)
    pub has_special_values: bool,
}

impl FloatFormat {
    /// Standard IEEE 754 single precision (FP32)
    pub const FP32: Self = Self {
        bits: 32,
        exponent_bits: 8,
        mantissa_bits: 23,
        exponent_bias: 127,
        has_implicit_bit: true,
        has_special_values: true,
    };

    /// IEEE 754 half precision (FP16)
    pub const FP16: Self = Self {
        bits: 16,
        exponent_bits: 5,
        mantissa_bits: 10,
        exponent_bias: 15,
        has_implicit_bit: true,
        has_special_values: true,
    };

    /// Brain Float 16 (BF16) - used in ML for better range
    pub const BF16: Self = Self {
        bits: 16,
        exponent_bits: 8,
        mantissa_bits: 7,
        exponent_bias: 127,
        has_implicit_bit: true,
        has_special_values: true,
    };

    /// 8-bit float (E5M2 format - 5 exponent, 2 mantissa)
    pub const FP8_E5M2: Self = Self {
        bits: 8,
        exponent_bits: 5,
        mantissa_bits: 2,
        exponent_bias: 15,
        has_implicit_bit: true,
        has_special_values: true,
    };

    /// 8-bit float (E4M3 format - 4 exponent, 3 mantissa)
    pub const FP8_E4M3: Self = Self {
        bits: 8,
        exponent_bits: 4,
        mantissa_bits: 3,
        exponent_bias: 7,
        has_implicit_bit: true,
        has_special_values: true,
    };

    /// 6-bit float (E3M2 format - 3 exponent, 2 mantissa)
    pub const FP6_E3M2: Self = Self {
        bits: 6,
        exponent_bits: 3,
        mantissa_bits: 2,
        exponent_bias: 3,
        has_implicit_bit: true,
        has_special_values: false, // Too few bits for special values
    };

    /// 6-bit float (E4M1 format - 4 exponent, 1 mantissa)
    pub const FP6_E4M1: Self = Self {
        bits: 6,
        exponent_bits: 4,
        mantissa_bits: 1,
        exponent_bias: 7,
        has_implicit_bit: true,
        has_special_values: false,
    };

    /// 4-bit float (E2M1 format - 2 exponent, 1 mantissa)
    pub const FP4_E2M1: Self = Self {
        bits: 4,
        exponent_bits: 2,
        mantissa_bits: 1,
        exponent_bias: 1,
        has_implicit_bit: true,
        has_special_values: false,
    };

    /// Get sign bit mask
    pub fn sign_mask(&self) -> u64 {
        1u64 << (self.bits - 1)
    }

    /// Get exponent mask
    pub fn exponent_mask(&self) -> u64 {
        ((1u64 << self.exponent_bits) - 1) << self.mantissa_bits
    }

    /// Get mantissa mask
    pub fn mantissa_mask(&self) -> u64 {
        (1u64 << self.mantissa_bits) - 1
    }

    /// Maximum representable exponent
    pub fn max_exponent(&self) -> i32 {
        ((1 << self.exponent_bits) - 1) as i32 - self.exponent_bias
    }

    /// Minimum representable exponent
    pub fn min_exponent(&self) -> i32 {
        1 - self.exponent_bias
    }
}

/// Supported data types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    // Floating point types
    FP32,
    FP16,
    BF16,
    FP8E5M2,  // 8-bit float with 5 exp, 2 mantissa
    FP8E4M3,  // 8-bit float with 4 exp, 3 mantissa
    FP6E3M2,  // 6-bit float with 3 exp, 2 mantissa
    FP6E4M1,  // 6-bit float with 4 exp, 1 mantissa
    FP4E2M1,  // 4-bit float with 2 exp, 1 mantissa

    // Integer types
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,

    // Boolean
    Bool,
}

impl DType {
    /// Get the size in bytes needed to store this dtype
    pub fn size_in_bytes(&self) -> usize {
        match self {
            DType::FP32 => 4,
            DType::FP16 | DType::BF16 => 2,
            DType::FP8E5M2 | DType::FP8E4M3 => 1,
            DType::FP6E3M2 | DType::FP6E4M1 => 1, // Packed into bytes
            DType::FP4E2M1 => 1, // Packed into bytes
            DType::I64 | DType::U64 => 8,
            DType::I32 | DType::U32 => 4,
            DType::I16 | DType::U16 => 2,
            DType::I8 | DType::U8 => 1,
            DType::Bool => 1,
        }
    }

    /// Get the number of bits for this dtype
    pub fn bits(&self) -> usize {
        match self {
            DType::FP32 | DType::I32 | DType::U32 => 32,
            DType::FP16 | DType::BF16 | DType::I16 | DType::U16 => 16,
            DType::FP8E5M2 | DType::FP8E4M3 | DType::I8 | DType::U8 | DType::Bool => 8,
            DType::FP6E3M2 | DType::FP6E4M1 => 6,
            DType::FP4E2M1 => 4,
            DType::I64 | DType::U64 => 64,
        }
    }

    /// Get float format for floating point types
    pub fn float_format(&self) -> Option<FloatFormat> {
        match self {
            DType::FP32 => Some(FloatFormat::FP32),
            DType::FP16 => Some(FloatFormat::FP16),
            DType::BF16 => Some(FloatFormat::BF16),
            DType::FP8E5M2 => Some(FloatFormat::FP8_E5M2),
            DType::FP8E4M3 => Some(FloatFormat::FP8_E4M3),
            DType::FP6E3M2 => Some(FloatFormat::FP6_E3M2),
            DType::FP6E4M1 => Some(FloatFormat::FP6_E4M1),
            DType::FP4E2M1 => Some(FloatFormat::FP4_E2M1),
            _ => None,
        }
    }

    /// Check if this is a floating point type
    pub fn is_float(&self) -> bool {
        matches!(self,
            DType::FP32 | DType::FP16 | DType::BF16 |
            DType::FP8E5M2 | DType::FP8E4M3 |
            DType::FP6E3M2 | DType::FP6E4M1 | DType::FP4E2M1
        )
    }

    /// Check if this is an integer type
    pub fn is_integer(&self) -> bool {
        matches!(self,
            DType::I64 | DType::I32 | DType::I16 | DType::I8 |
            DType::U64 | DType::U32 | DType::U16 | DType::U8
        )
    }

    /// Check if this is a signed type
    pub fn is_signed(&self) -> bool {
        self.is_float() || matches!(self, DType::I64 | DType::I32 | DType::I16 | DType::I8)
    }

    /// Check if this type needs packing (sub-byte types)
    pub fn needs_packing(&self) -> bool {
        matches!(self, DType::FP6E3M2 | DType::FP6E4M1 | DType::FP4E2M1)
    }

    /// Get the number of elements that can be packed into a single byte
    pub fn elements_per_byte(&self) -> usize {
        match self {
            DType::FP4E2M1 => 2,  // 2 x 4-bit values per byte
            DType::FP6E3M2 | DType::FP6E4M1 => 1, // Need padding, so 1 per byte for simplicity
            _ => 1,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DType::FP32 => write!(f, "fp32"),
            DType::FP16 => write!(f, "fp16"),
            DType::BF16 => write!(f, "bf16"),
            DType::FP8E5M2 => write!(f, "fp8e5m2"),
            DType::FP8E4M3 => write!(f, "fp8e4m3"),
            DType::FP6E3M2 => write!(f, "fp6e3m2"),
            DType::FP6E4M1 => write!(f, "fp6e4m1"),
            DType::FP4E2M1 => write!(f, "fp4e2m1"),
            DType::I64 => write!(f, "i64"),
            DType::I32 => write!(f, "i32"),
            DType::I16 => write!(f, "i16"),
            DType::I8 => write!(f, "i8"),
            DType::U64 => write!(f, "u64"),
            DType::U32 => write!(f, "u32"),
            DType::U16 => write!(f, "u16"),
            DType::U8 => write!(f, "u8"),
            DType::Bool => write!(f, "bool"),
        }
    }
}

/// Raw bits representation for float conversion
#[repr(C)]
pub union FloatBits {
    pub f32: f32,
    pub u32: u32,
}

/// Convert f32 to bits representation
pub fn f32_to_bits(value: f32) -> u32 {
    unsafe { FloatBits { f32: value }.u32 }
}

/// Convert bits to f32 representation
pub fn bits_to_f32(bits: u32) -> f32 {
    unsafe { FloatBits { u32: bits }.f32 }
}

/// Pack/unpack floating point values according to format
pub struct FloatPacker;

impl FloatPacker {
    /// Pack a f32 value into specified format bits
    pub fn pack_f32(value: f32, format: &FloatFormat) -> u64 {
        if format.bits == 32 {
            return f32_to_bits(value) as u64;
        }

        let bits = f32_to_bits(value);
        let sign = (bits >> 31) & 1;
        let exponent = ((bits >> 23) & 0xFF) as i32;
        let mantissa = bits & 0x7FFFFF;

        // Handle special cases
        if exponent == 0xFF {
            // Infinity or NaN
            if format.has_special_values {
                let new_exp = ((1 << format.exponent_bits) - 1) << format.mantissa_bits;
                let new_mantissa = if mantissa != 0 {
                    1 // Preserve NaN
                } else {
                    0 // Infinity
                };
                return ((sign as u64) << (format.bits - 1)) | (new_exp as u64) | new_mantissa;
            } else {
                // Clamp to max value
                let max_exp = ((1 << format.exponent_bits) - 2) << format.mantissa_bits;
                let max_mantissa = (1 << format.mantissa_bits) - 1;
                return ((sign as u64) << (format.bits - 1)) | (max_exp as u64) | max_mantissa;
            }
        }

        // Adjust exponent
        let adjusted_exp = exponent - 127 + format.exponent_bias;

        if adjusted_exp <= 0 {
            // Underflow to zero or denormal
            if adjusted_exp < -(format.mantissa_bits as i32) {
                return (sign as u64) << (format.bits - 1); // Return signed zero
            }
            // Handle denormal numbers
            let shift = 1 - adjusted_exp;
            let new_mantissa = (mantissa | 0x800000) >> (23 - format.mantissa_bits as usize + shift as usize);
            return ((sign as u64) << (format.bits - 1)) | (new_mantissa as u64);
        } else if adjusted_exp >= ((1 << format.exponent_bits) - 1) {
            // Overflow to infinity or max value
            if format.has_special_values {
                let inf_exp = ((1 << format.exponent_bits) - 1) << format.mantissa_bits;
                return ((sign as u64) << (format.bits - 1)) | (inf_exp as u64);
            } else {
                // Clamp to max value
                let max_exp = ((1 << format.exponent_bits) - 2) << format.mantissa_bits;
                let max_mantissa = (1 << format.mantissa_bits) - 1;
                return ((sign as u64) << (format.bits - 1)) | (max_exp as u64) | max_mantissa;
            }
        }

        // Normal number
        let new_mantissa = mantissa >> (23 - format.mantissa_bits);
        let packed = ((sign as u64) << (format.bits - 1)) |
                    ((adjusted_exp as u64) << format.mantissa_bits) |
                    (new_mantissa as u64);

        packed
    }

    /// Unpack format bits to f32 value
    pub fn unpack_to_f32(bits: u64, format: &FloatFormat) -> f32 {
        if format.bits == 32 {
            return bits_to_f32(bits as u32);
        }

        let sign = (bits >> (format.bits - 1)) & 1;
        let exponent = ((bits >> format.mantissa_bits) & ((1 << format.exponent_bits) - 1)) as i32;
        let mantissa = bits & ((1 << format.mantissa_bits) - 1);

        // Handle special cases
        if exponent == ((1 << format.exponent_bits) - 1) {
            if format.has_special_values {
                // Infinity or NaN
                let f32_exp = 0xFF << 23;
                let f32_mantissa = if mantissa != 0 {
                    1 << 22 // NaN
                } else {
                    0 // Infinity
                };
                let f32_bits = ((sign as u32) << 31) | f32_exp | f32_mantissa;
                return bits_to_f32(f32_bits);
            }
        }

        if exponent == 0 {
            if mantissa == 0 {
                // Zero
                return if sign != 0 { -0.0 } else { 0.0 };
            }
            // Denormal number - need to handle specially
            // For simplicity, convert to smallest normal for now
            let f32_exp = 1;
            let f32_mantissa = (mantissa as u32) << (23 - format.mantissa_bits);
            let f32_bits = ((sign as u32) << 31) | (f32_exp << 23) | f32_mantissa;
            return bits_to_f32(f32_bits) * f32::powi(2.0, -126 + format.exponent_bias);
        }

        // Normal number
        let adjusted_exp = exponent - format.exponent_bias + 127;
        let f32_mantissa = (mantissa as u32) << (23 - format.mantissa_bits);
        let f32_bits = ((sign as u32) << 31) | ((adjusted_exp as u32) << 23) | f32_mantissa;

        bits_to_f32(f32_bits)
    }
}

/// Storage for packed sub-byte floating point values
pub struct PackedStorage {
    data: Vec<u8>,
    dtype: DType,
    num_elements: usize,
}

impl PackedStorage {
    /// Create new packed storage
    pub fn new(dtype: DType, num_elements: usize) -> Self {
        let bits_per_element = dtype.bits();
        let total_bits = num_elements * bits_per_element;
        let num_bytes = (total_bits + 7) / 8; // Round up to nearest byte

        PackedStorage {
            data: vec![0u8; num_bytes],
            dtype,
            num_elements,
        }
    }

    /// Set value at index
    pub fn set(&mut self, index: usize, value: f32) {
        if index >= self.num_elements {
            panic!("Index {} out of bounds for packed storage with {} elements", index, self.num_elements);
        }

        let format = self.dtype.float_format().expect("PackedStorage only supports float types");
        let packed_bits = FloatPacker::pack_f32(value, &format);

        match self.dtype {
            DType::FP4E2M1 => {
                // 4-bit values, 2 per byte
                let byte_idx = index / 2;
                let bit_offset = (index % 2) * 4;
                self.data[byte_idx] = (self.data[byte_idx] & !(0xF << bit_offset)) |
                                      ((packed_bits as u8 & 0xF) << bit_offset);
            }
            DType::FP6E3M2 | DType::FP6E4M1 => {
                // 6-bit values, store in single byte with padding
                self.data[index] = packed_bits as u8 & 0x3F;
            }
            _ => panic!("Unsupported dtype for packed storage: {:?}", self.dtype),
        }
    }

    /// Get value at index
    pub fn get(&self, index: usize) -> f32 {
        if index >= self.num_elements {
            panic!("Index {} out of bounds for packed storage with {} elements", index, self.num_elements);
        }

        let format = self.dtype.float_format().expect("PackedStorage only supports float types");

        let bits = match self.dtype {
            DType::FP4E2M1 => {
                let byte_idx = index / 2;
                let bit_offset = (index % 2) * 4;
                ((self.data[byte_idx] >> bit_offset) & 0xF) as u64
            }
            DType::FP6E3M2 | DType::FP6E4M1 => {
                (self.data[index] & 0x3F) as u64
            }
            _ => panic!("Unsupported dtype for packed storage: {:?}", self.dtype),
        };

        FloatPacker::unpack_to_f32(bits, &format)
    }

    /// Get raw bytes
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Get mutable raw bytes
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

/// Type conversion utilities
pub struct TypeConverter;

impl TypeConverter {
    /// Convert between floating point types
    pub fn convert_float(value: f32, from: DType, to: DType) -> f32 {
        if from == to {
            return value;
        }

        // For now, convert through f32 as intermediate
        // In production, you'd want direct conversions for efficiency
        if let (Some(_from_format), Some(to_format)) = (from.float_format(), to.float_format()) {
            let bits = FloatPacker::pack_f32(value, &to_format);
            FloatPacker::unpack_to_f32(bits, &to_format)
        } else {
            value
        }
    }

    /// Quantize f32 to lower precision
    pub fn quantize(value: f32, dtype: DType) -> f32 {
        if let Some(format) = dtype.float_format() {
            let bits = FloatPacker::pack_f32(value, &format);
            FloatPacker::unpack_to_f32(bits, &format)
        } else {
            value
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_float_format_masks() {
        let fp32 = FloatFormat::FP32;
        assert_eq!(fp32.sign_mask(), 0x80000000);
        assert_eq!(fp32.exponent_mask(), 0x7F800000);
        assert_eq!(fp32.mantissa_mask(), 0x007FFFFF);

        let fp16 = FloatFormat::FP16;
        assert_eq!(fp16.sign_mask(), 0x8000);
        assert_eq!(fp16.exponent_mask(), 0x7C00);
        assert_eq!(fp16.mantissa_mask(), 0x03FF);
    }

    #[test]
    fn test_fp32_conversion() {
        let value = 3.14159f32;
        let bits = f32_to_bits(value);
        let recovered = bits_to_f32(bits);
        assert_eq!(value, recovered);
    }

    #[test]
    fn test_fp16_packing() {
        let format = FloatFormat::FP16;

        // Test normal number
        let value = 1.5f32;
        let packed = FloatPacker::pack_f32(value, &format);
        let unpacked = FloatPacker::unpack_to_f32(packed, &format);
        assert!((value - unpacked).abs() < 0.001);

        // Test zero
        let zero_packed = FloatPacker::pack_f32(0.0, &format);
        let zero_unpacked = FloatPacker::unpack_to_f32(zero_packed, &format);
        assert_eq!(zero_unpacked, 0.0);
    }

    #[test]
    fn test_packed_storage() {
        let mut storage = PackedStorage::new(DType::FP4E2M1, 4);

        storage.set(0, 1.0);
        storage.set(1, -1.0);
        storage.set(2, 0.5);
        storage.set(3, 2.0);

        // Values will be quantized to 4-bit precision
        assert!(storage.get(0) > 0.0);
        assert!(storage.get(1) < 0.0);
    }
}