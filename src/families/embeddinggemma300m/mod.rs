//! EmbeddingGemma 300m (`google/embeddinggemma-300m`) text embeddings.
//!
//! Bidirectional Gemma-3 text encoder (768-d, 2K context, 24 layers alternating 5:1 sliding
//! window 512 / full attention) with `(1 + weight)` RMSNorm, `q_norm`/`k_norm`, local vs global
//! RoPE bases, GQA, GeLU-tanh gated MLP, `Pooling::Mean`, two linear projection heads (`2_Dense`
//! 768->3072 and `3_Dense` 3072->768), and L2 normalization via `Encoder::post_pool`.
//!
//! Own code: Gemma-3 config & Dense head configs, layer graph, `2_Dense -> 3_Dense` `post_pool`
//! projection, and task prompt constants. Core blocks skipped: `preprocess.rs` (text-only family,
//! `Image = ()`).

pub mod config;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Linear, VarBuilder};
use tokenizers::Tokenizer;

use crate::attention::{attention, heads_first, padding_mask};
use crate::mlp::{Activation, GatedMlp};
use crate::norm::RmsNorm;
use crate::rope;
use crate::weights::{Checkpoint, TokenTable, linear_no_bias, model_dir};
use crate::{Encoder, Hidden, Pooling};

pub use config::{Config, DenseConfig};

pub const EMBED_DIM: usize = 768;
pub const MODEL_ID: &str = "google/embeddinggemma-300m";
pub const MIRROR_MODEL_ID: &str = "unsloth/embeddinggemma-300m";
pub const DEFAULT_BATCH_SIZE: usize = 4;
const MODEL_FILES: [&str; 7] = [
    "config.json",
    "tokenizer.json",
    "model.safetensors",
    "2_Dense/config.json",
    "2_Dense/model.safetensors",
    "3_Dense/config.json",
    "3_Dense/model.safetensors",
];

pub mod prompts {
    pub const SEARCH_QUERY: &str = "task: search result | query: ";
    pub const DOCUMENT: &str = "title: none | text: ";
    pub const CLUSTERING: &str = "task: clustering | query: ";
    pub const CLASSIFICATION: &str = "task: classification | query: ";
    pub const SENTENCE_SIMILARITY: &str = "task: sentence similarity | query: ";
}

struct Gemma3Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f64,
    sliding: bool,
}

impl Gemma3Attention {
    fn new(cfg: &Config, sliding: bool, vb: VarBuilder) -> Result<Self> {
        let (h, kv, hd, hs) = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.hidden_size,
        );
        Ok(Self {
            q_proj: linear_no_bias(hs, h * hd, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(hs, kv * hd, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(hs, kv * hd, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(h * hd, hs, vb.pp("o_proj"))?,
            q_norm: RmsNorm::new_plus_one(hd, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new_plus_one(hd, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_heads: h,
            num_kv_heads: kv,
            head_dim: hd,
            scale: 1.0 / (cfg.query_pre_attn_scalar as f64).sqrt(),
            sliding,
        })
    }

    fn forward(&self, xs: &Tensor, cos: &Tensor, sin: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let hd = self.head_dim;
        let q = self.q_norm.forward(&self.q_proj.forward(xs)?.reshape((
            b,
            s,
            self.num_heads,
            hd,
        ))?)?;
        let k = self.k_norm.forward(&self.k_proj.forward(xs)?.reshape((
            b,
            s,
            self.num_kv_heads,
            hd,
        ))?)?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, hd))?;
        let q = (rope::apply(&heads_first(&q)?, cos, sin)? * self.scale)?;
        let k = rope::apply(&heads_first(&k)?, cos, sin)?;
        let v = heads_first(&v)?;
        let out = attention(&q, &k, &v, Some(mask))?;
        Ok(out
            .transpose(1, 2)?
            .reshape((b, s, self.num_heads * hd))?
            .apply(&self.o_proj)?)
    }
}

struct Gemma3Layer {
    attn: Gemma3Attention,
    mlp: GatedMlp,
    input_ln: RmsNorm,
    post_attn_ln: RmsNorm,
    pre_ff_ln: RmsNorm,
    post_ff_ln: RmsNorm,
}

impl Gemma3Layer {
    fn new(cfg: &Config, sliding: bool, act: Activation, vb: VarBuilder) -> Result<Self> {
        let (h, i, eps) = (cfg.hidden_size, cfg.intermediate_size, cfg.rms_norm_eps);
        let mlp = vb.pp("mlp");
        Ok(Self {
            attn: Gemma3Attention::new(cfg, sliding, vb.pp("self_attn"))?,
            mlp: GatedMlp {
                gate: linear_no_bias(h, i, mlp.pp("gate_proj"))?,
                up: linear_no_bias(h, i, mlp.pp("up_proj"))?,
                down: linear_no_bias(i, h, mlp.pp("down_proj"))?,
                act,
            },
            input_ln: RmsNorm::new_plus_one(h, eps, vb.pp("input_layernorm"))?,
            post_attn_ln: RmsNorm::new_plus_one(h, eps, vb.pp("post_attention_layernorm"))?,
            pre_ff_ln: RmsNorm::new_plus_one(h, eps, vb.pp("pre_feedforward_layernorm"))?,
            post_ff_ln: RmsNorm::new_plus_one(h, eps, vb.pp("post_feedforward_layernorm"))?,
        })
    }

    fn forward(&self, xs: &Tensor, cos: &Tensor, sin: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let h = self
            .attn
            .forward(&self.input_ln.forward(xs)?, cos, sin, mask)?;
        let xs = (xs + self.post_attn_ln.forward(&h)?)?;
        let ff = self.mlp.forward(&self.pre_ff_ln.forward(&xs)?)?;
        Ok((xs + self.post_ff_ln.forward(&ff)?)?)
    }
}

pub struct EmbeddingGemma300m {
    cfg: Config,
    tokenizer: Tokenizer,
    table: TokenTable,
    layers: Vec<Gemma3Layer>,
    norm: RmsNorm,
    dense2: Linear,
    dense3: Linear,
    device: Device,
    dtype: DType,
    batch_size: usize,
    max_tokens: usize,
}

impl EmbeddingGemma300m {
    pub fn load(model: &str, device: &Device) -> Result<Self> {
        Self::load_with(model, device, DType::F32)
    }

    pub fn load_with(model: &str, device: &Device, dtype: DType) -> Result<Self> {
        ensure!(
            matches!(dtype, DType::F32 | DType::BF16 | DType::F16),
            "unsupported dtype {dtype:?}"
        );
        let dir = resolve_model_dir(model)?;
        let cfg = Config::from_file(&dir.join("config.json"))?;
        let d2_cfg = DenseConfig::from_file(&dir.join("2_Dense/config.json"))?;
        let d3_cfg = DenseConfig::from_file(&dir.join("3_Dense/config.json"))?;
        ensure!(
            d2_cfg.in_features == cfg.hidden_size && d2_cfg.out_features == d3_cfg.in_features,
            "dense head mismatch: 2_Dense ({}, {}) vs hidden {} / 3_Dense ({}, {})",
            d2_cfg.in_features,
            d2_cfg.out_features,
            cfg.hidden_size,
            d3_cfg.in_features,
            d3_cfg.out_features
        );
        let mut tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
        let max_tokens = cfg.max_position_embeddings;
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: max_tokens,
                ..Default::default()
            }))
            .map_err(anyhow::Error::msg)?;
        let ckpt = Checkpoint::new(&dir.join("model.safetensors"))?;
        let vb = ckpt.var_builder(dtype, device)?;
        let act = Activation::from_config(&cfg.hidden_activation)?;
        let layers_vb = vb.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Gemma3Layer::new(
                &cfg,
                cfg.is_sliding(i),
                act,
                layers_vb.pp(i),
            )?);
        }
        let norm = RmsNorm::new_plus_one(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;
        drop(vb);
        let ckpt2 = Checkpoint::new(&dir.join("2_Dense/model.safetensors"))?;
        let vb2 = ckpt2.var_builder(DType::F32, device)?;
        let dense2 = linear_no_bias(d2_cfg.in_features, d2_cfg.out_features, vb2.pp("linear"))?;
        drop(vb2);
        let ckpt3 = Checkpoint::new(&dir.join("3_Dense/model.safetensors"))?;
        let vb3 = ckpt3.var_builder(DType::F32, device)?;
        let dense3 = linear_no_bias(d3_cfg.in_features, d3_cfg.out_features, vb3.pp("linear"))?;
        drop(vb3);
        let table = ckpt.token_table("embed_tokens.weight", cfg.vocab_size, cfg.hidden_size)?;
        Ok(Self {
            cfg,
            tokenizer,
            table,
            layers,
            norm,
            dense2,
            dense3,
            device: device.clone(),
            dtype,
            batch_size: DEFAULT_BATCH_SIZE,
            max_tokens,
        })
    }

    pub fn with_batch_size(mut self, n: usize) -> Self {
        self.batch_size = n.max(1);
        self
    }

    pub fn with_max_tokens(mut self, n: usize) -> Result<Self> {
        let cap = self.cfg.max_position_embeddings;
        ensure!(n >= 2 && n <= cap, "max_tokens {n} outside 2..={cap}");
        self.max_tokens = n;
        self.tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: n,
                ..Default::default()
            }))
            .map_err(anyhow::Error::msg)?;
        Ok(self)
    }

    fn forward_ids(&self, ids_list: Vec<Vec<u32>>) -> Result<Hidden> {
        let s = ids_list.iter().map(Vec::len).max().context("empty batch")?;
        let h = self.cfg.hidden_size;
        let embed_scale = (h as f64).sqrt();
        let mut rows = Vec::with_capacity(ids_list.len());
        let mut lengths = Vec::with_capacity(ids_list.len());
        for mut ids in ids_list {
            let len = ids.len();
            if len < s {
                ids.resize(s, self.cfg.pad_token_id);
            }
            let raw = self.table.rows(&ids)?;
            let word = (Tensor::from_vec(raw, (s, h), &self.device)? * embed_scale)?
                .to_dtype(self.dtype)?;
            rows.push(word);
            lengths.push(len);
        }
        let mut xs = Tensor::stack(&rows, 0)?;
        let (local_cos, local_sin) = rope::tables_1d(
            s,
            self.cfg.head_dim,
            self.cfg.rope_local_base_freq,
            self.dtype,
            &self.device,
        )?;
        let (global_cos, global_sin) = rope::tables_1d(
            s,
            self.cfg.head_dim,
            self.cfg.rope_theta,
            self.dtype,
            &self.device,
        )?;
        let full_mask = padding_mask(&lengths, s, None, &self.device)?;
        // Bidirectional Gemma 3 halves sliding_window around each token: |q - k| <= sliding_window / 2.
        let half_window = self.cfg.sliding_window / 2;
        let sliding_mask = if s > half_window + 1 {
            padding_mask(&lengths, s, Some(half_window), &self.device)?
        } else {
            full_mask.clone()
        };
        for layer in &self.layers {
            let (cos, sin, mask) = if layer.attn.sliding {
                (&local_cos, &local_sin, &sliding_mask)
            } else {
                (&global_cos, &global_sin, &full_mask)
            };
            xs = layer.forward(&xs, cos, sin, mask)?;
        }
        let states = self.norm.forward(&xs)?.to_dtype(DType::F32)?;
        Ok(Hidden { states, lengths })
    }
}

impl Encoder for EmbeddingGemma300m {
    type Image = ();

    fn dim(&self) -> usize {
        self.dense3.weight().dims()[0]
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn pooling(&self) -> Pooling {
        Pooling::Mean
    }

    fn preprocess(&self, _img: &image::DynamicImage) -> Result<()> {
        bail!("embeddinggemma-300m is text-only")
    }

    fn forward_images(&self, _batch: &[()], _prompt: Option<&str>) -> Result<Hidden> {
        bail!("embeddinggemma-300m is text-only")
    }

    fn forward_texts(&self, batch: &[&str], prompt: Option<&str>) -> Result<Hidden> {
        let p = prompt.unwrap_or("");
        let mut ids_list = Vec::with_capacity(batch.len());
        for t in batch {
            let enc = self
                .tokenizer
                .encode(format!("{p}{t}"), true)
                .map_err(anyhow::Error::msg)?;
            ids_list.push(enc.get_ids().to_vec());
        }
        self.forward_ids(ids_list)
    }

    fn post_pool(&self, pooled: Tensor) -> Result<Tensor> {
        Ok(self.dense3.forward(&self.dense2.forward(&pooled)?)?)
    }
}

pub fn resolve_model_dir(model: &str) -> Result<std::path::PathBuf> {
    model_dir(model, "main", &MODEL_FILES, true)
}

pub fn cached_model_dir(model: &str) -> Option<std::path::PathBuf> {
    model_dir(model, "main", &MODEL_FILES, false).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Tensor;
    use candle_nn::VarMap;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    fn synthetic_encoder(dev: &Device) -> Result<(EmbeddingGemma300m, std::path::PathBuf)> {
        let cfg = Config {
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            hidden_activation: "gelu_pytorch_tanh".to_string(),
            max_position_embeddings: 32,
            query_pre_attn_scalar: 4,
            rms_norm_eps: 1e-6,
            rope_local_base_freq: 10000.0,
            rope_theta: 1000000.0,
            sliding_window: 3,
            use_bidirectional_attention: true,
            vocab_size: 8,
            pad_token_id: 0,
            layer_types: vec!["sliding_attention".into(), "full_attention".into()],
        };
        let dir = std::env::temp_dir().join(format!(
            "candle-embeddings-gemma300m-synth-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir)?;
        let embed_weights: Vec<f32> = (0..cfg.vocab_size * cfg.hidden_size)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
            .collect();
        let embed_bytes: Vec<u8> = embed_weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        let st_path = dir.join("embed.safetensors");
        safetensors::tensor::serialize_to_file(
            [(
                "embed_tokens.weight".to_string(),
                safetensors::tensor::TensorView::new(
                    safetensors::Dtype::F32,
                    vec![cfg.vocab_size, cfg.hidden_size],
                    &embed_bytes,
                )?,
            )],
            None,
            &st_path,
        )?;
        let ckpt = Checkpoint::new(&st_path)?;
        let table = ckpt.token_table("embed_tokens.weight", cfg.vocab_size, cfg.hidden_size)?;

        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, dev);
        let init_linear = |in_d, out_d, lvb: VarBuilder| -> Result<Linear> {
            let n = in_d * out_d;
            let data: Vec<f32> = (0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.05).collect();
            let w = Tensor::from_vec(data, (out_d, in_d), dev)?;
            let _ = lvb.get_with_hints((out_d, in_d), "weight", candle_nn::Init::Const(0.0))?;
            Ok(Linear::new(w, None))
        };
        let act = Activation::GeluTanh;
        let mut layers = Vec::new();
        for (i, _) in cfg.layer_types.iter().enumerate() {
            let lvb = vb.pp("layers").pp(i);
            let sliding = cfg.is_sliding(i);
            let (h, kv, hd, hs, isz) = (
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.hidden_size,
                cfg.intermediate_size,
            );
            let avb = lvb.pp("self_attn");
            let attn = Gemma3Attention {
                q_proj: init_linear(hs, h * hd, avb.pp("q_proj"))?,
                k_proj: init_linear(hs, kv * hd, avb.pp("k_proj"))?,
                v_proj: init_linear(hs, kv * hd, avb.pp("v_proj"))?,
                o_proj: init_linear(h * hd, hs, avb.pp("o_proj"))?,
                q_norm: RmsNorm::new_plus_one(hd, cfg.rms_norm_eps, avb.pp("q_norm"))?,
                k_norm: RmsNorm::new_plus_one(hd, cfg.rms_norm_eps, avb.pp("k_norm"))?,
                num_heads: h,
                num_kv_heads: kv,
                head_dim: hd,
                scale: 1.0 / (cfg.query_pre_attn_scalar as f64).sqrt(),
                sliding,
            };
            let mvb = lvb.pp("mlp");
            layers.push(Gemma3Layer {
                attn,
                mlp: GatedMlp {
                    gate: init_linear(hs, isz, mvb.pp("gate_proj"))?,
                    up: init_linear(hs, isz, mvb.pp("up_proj"))?,
                    down: init_linear(isz, hs, mvb.pp("down_proj"))?,
                    act,
                },
                input_ln: RmsNorm::new_plus_one(hs, cfg.rms_norm_eps, lvb.pp("input_layernorm"))?,
                post_attn_ln: RmsNorm::new_plus_one(
                    hs,
                    cfg.rms_norm_eps,
                    lvb.pp("post_attention_layernorm"),
                )?,
                pre_ff_ln: RmsNorm::new_plus_one(
                    hs,
                    cfg.rms_norm_eps,
                    lvb.pp("pre_feedforward_layernorm"),
                )?,
                post_ff_ln: RmsNorm::new_plus_one(
                    hs,
                    cfg.rms_norm_eps,
                    lvb.pp("post_feedforward_layernorm"),
                )?,
            });
        }
        let norm = RmsNorm::new_plus_one(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;
        let dense2 = init_linear(8, 12, vb.pp("d2"))?;
        let dense3 = init_linear(12, 6, vb.pp("d3"))?;

        let vocab = [
            ("<pad>".to_string(), 0u32),
            ("alpha".to_string(), 1),
            ("beta".to_string(), 2),
            ("gamma".to_string(), 3),
            ("delta".to_string(), 4),
            ("<unk>".to_string(), 5),
        ]
        .into_iter()
        .collect();
        let wl = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".into())
            .build()
            .map_err(anyhow::Error::msg)?;
        let mut tokenizer = Tokenizer::new(wl);
        tokenizer.with_pre_tokenizer(Some(Whitespace));

        Ok((
            EmbeddingGemma300m {
                cfg,
                tokenizer,
                table,
                layers,
                norm,
                dense2,
                dense3,
                device: dev.clone(),
                dtype: DType::F32,
                batch_size: 2,
                max_tokens: 32,
            },
            dir,
        ))
    }

    #[test]
    fn synthetic_forward_and_padding_invariant() -> Result<()> {
        let dev = Device::Cpu;
        let (enc, dir) = synthetic_encoder(&dev)?;
        assert_eq!(enc.dim(), 6);
        let alone = enc.embed_texts(&["alpha beta"], None)?;
        let paired = enc.embed_texts(&["alpha beta", "gamma delta alpha beta"], None)?;
        assert_eq!(alone[0].len(), 6);
        let norm: f32 = alone[0].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
        let diff: f32 = alone[0]
            .iter()
            .zip(&paired[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(diff < 1e-5, "padding affected shorter row by {diff}");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
