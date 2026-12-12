//! Configuration for `google/embeddinggemma-300m` and compatible Gemma-3 bidirectional text embedders.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_activation: String,
    pub max_position_embeddings: usize,
    pub query_pre_attn_scalar: usize,
    pub rms_norm_eps: f64,
    pub rope_local_base_freq: f64,
    pub rope_theta: f64,
    pub sliding_window: usize,
    #[serde(default)]
    pub use_bidirectional_attention: bool,
    pub vocab_size: usize,
    pub pad_token_id: u32,
    pub layer_types: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DenseConfig {
    pub in_features: usize,
    pub out_features: usize,
    #[serde(default)]
    pub bias: bool,
}

impl Config {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let cfg: Self =
            serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.use_bidirectional_attention,
            "use_bidirectional_attention=false is not supported"
        );
        ensure!(
            self.num_key_value_heads > 0,
            "num_key_value_heads must be > 0"
        );
        ensure!(
            self.num_attention_heads
                .is_multiple_of(self.num_key_value_heads),
            "num_attention_heads {} not divisible by num_key_value_heads {}",
            self.num_attention_heads,
            self.num_key_value_heads
        );
        ensure!(
            self.layer_types.len() == self.num_hidden_layers,
            "layer_types len {} != num_hidden_layers {}",
            self.layer_types.len(),
            self.num_hidden_layers
        );
        for (i, t) in self.layer_types.iter().enumerate() {
            if !matches!(t.as_str(), "sliding_attention" | "full_attention") {
                bail!("layer {i}: unsupported layer_type {t:?}");
            }
        }
        Ok(())
    }

    pub fn is_sliding(&self, layer: usize) -> bool {
        self.layer_types[layer] == "sliding_attention"
    }
}

impl DenseConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let cfg: Self =
            serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
        if cfg.bias {
            bail!(
                "DenseConfig bias=true in {} is not implemented",
                path.display()
            );
        }
        Ok(cfg)
    }
}
