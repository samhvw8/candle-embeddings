//! Normalization layers: RMSNorm (weight as stored, and `1 + weight`) and LayerNorm.

use candle_core::{DType, Module, Result, Tensor};
use candle_nn::VarBuilder;

/// `x * (mean(x^2) + eps)^-0.5 * weight`, with the weight used as stored (or `1 + weight`).
///
/// Runs candle's fused kernel, which accumulates in f32 for every dtype, as transformers does.
#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f32,
}

impl RmsNorm {
    /// Weight at `<vb>.weight`, shape `(dim,)`.
    pub fn new(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(dim, "weight")?,
            eps: eps as f32,
        })
    }

    /// Gemma-style RMSNorm: folds `1 + weight` in f32 at load, then casts back to `vb.dtype()`.
    pub fn new_plus_one(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let dt = vb.dtype();
        let w = (vb.get(dim, "weight")?.to_dtype(DType::F32)? + 1.0)?.to_dtype(dt)?;
        Ok(Self {
            weight: w,
            eps: eps as f32,
        })
    }

    /// The `with_scale=False` variant: no stored weight.
    pub fn without_scale(dim: usize, eps: f64, vb: &VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: Tensor::ones(dim, vb.dtype(), vb.device())?,
            eps: eps as f32,
        })
    }
}

impl Module for RmsNorm {
    /// Normalizes the last dim. Run it on a contiguous layout: on a transposed tensor candle falls
    /// back to strided kernels (38 of ~90 ms per vision layer on the M1 Pro, recipe step 2).
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        candle_nn::ops::rms_norm(&x.contiguous()?, &self.weight, self.eps)
    }
}

/// Standard LayerNorm `(x - mean) / sqrt(var + eps) * weight + bias`, accumulating in f32.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f32,
}

impl LayerNorm {
    pub fn new(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(dim, "weight")?,
            bias: vb.get(dim, "bias")?,
            eps: eps as f32,
        })
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let x32 = x.contiguous()?.to_dtype(DType::F32)?;
        let mean = x32.mean_keepdim(candle_core::D::Minus1)?;
        let diff = x32.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let inv = (var + self.eps as f64)?.sqrt()?;
        let norm = diff.broadcast_div(&inv)?.to_dtype(dt)?;
        norm.broadcast_mul(&self.weight)?.broadcast_add(&self.bias)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::VarMap;

    #[test]
    fn rms_plus_one_and_layer_norm_match_formula() -> Result<()> {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let _ = vb
            .pp("rms")
            .get_with_hints(2, "weight", candle_nn::Init::Const(0.5))?;
        let rms = RmsNorm::new_plus_one(2, 1e-6, vb.pp("rms"))?;
        let y: Vec<f32> = rms.forward(&Tensor::new(&[1f32, 1.0], &dev)?)?.to_vec1()?;
        assert!((y[0] - 1.5).abs() < 1e-5, "{y:?}");

        let _ = vb
            .pp("ln")
            .get_with_hints(2, "weight", candle_nn::Init::Const(2.0))?;
        let _ = vb
            .pp("ln")
            .get_with_hints(2, "bias", candle_nn::Init::Const(1.0))?;
        let ln = LayerNorm::new(2, 1e-12, vb.pp("ln"))?;
        let z: Vec<f32> = ln.forward(&Tensor::new(&[0f32, 2.0], &dev)?)?.to_vec1()?;
        assert!(
            (z[0] - (-1.0)).abs() < 1e-5 && (z[1] - 3.0).abs() < 1e-5,
            "{z:?}"
        );
        Ok(())
    }
}
