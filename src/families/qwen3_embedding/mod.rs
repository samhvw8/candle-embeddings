//! Qwen3 Embedding (`Qwen/Qwen3-Embedding-0.6B`) text embeddings.
//!
//! Causal Qwen3 text encoder (596M params, 1024-d, 32K context) with `q_norm`/`k_norm`, RoPE,
//! GQA, SiLU gated MLP, `Pooling::LastToken` (on the trailing `<|endoftext|>` token), and L2
//! normalization.
//!
//! Own code: Qwen3 config, weight map (`embed_tokens`, `layers.*`, `norm`), `eos_token_id`
//! sequence termination, and instruction prompt helpers. Core blocks skipped: `preprocess.rs`
//! (text-only family, `Image = ()`).

pub mod config;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Linear, VarBuilder};
use tokenizers::Tokenizer;

use crate::attention::{attention, causal_padding_mask, heads_first};
use crate::mlp::{Activation, GatedMlp};
use crate::norm::RmsNorm;
use crate::rope;
use crate::weights::{Checkpoint, TokenTable, linear_no_bias, model_dir};
use crate::{Encoder, Hidden, Pooling};

pub use config::Config;

pub const EMBED_DIM: usize = 1024;
pub const MODEL_ID: &str = "Qwen/Qwen3-Embedding-0.6B";
pub const MODEL_REVISION: &str = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3";
pub const DEFAULT_BATCH_SIZE: usize = 4;
const MODEL_FILES: [&str; 3] = ["config.json", "tokenizer.json", "model.safetensors"];

pub mod prompts {
    pub const SEARCH_QUERY: &str = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:";
    pub const DOCUMENT: &str = "";

    pub fn instruct(task: &str, query: &str) -> String {
        format!("Instruct: {task}\nQuery:{query}")
    }
}

struct QwenAttention {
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
}

impl QwenAttention {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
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
            q_norm: RmsNorm::new(hd, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(hd, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_heads: h,
            num_kv_heads: kv,
            head_dim: hd,
            scale: 1.0 / (hd as f64).sqrt(),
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

struct QwenLayer {
    attn: QwenAttention,
    mlp: GatedMlp,
    input_ln: RmsNorm,
    post_attn_ln: RmsNorm,
}

impl QwenLayer {
    fn new(cfg: &Config, act: Activation, vb: VarBuilder) -> Result<Self> {
        let (h, i, eps) = (cfg.hidden_size, cfg.intermediate_size, cfg.rms_norm_eps);
        let mlp = vb.pp("mlp");
        Ok(Self {
            attn: QwenAttention::new(cfg, vb.pp("self_attn"))?,
            mlp: GatedMlp {
                gate: linear_no_bias(h, i, mlp.pp("gate_proj"))?,
                up: linear_no_bias(h, i, mlp.pp("up_proj"))?,
                down: linear_no_bias(i, h, mlp.pp("down_proj"))?,
                act,
            },
            input_ln: RmsNorm::new(h, eps, vb.pp("input_layernorm"))?,
            post_attn_ln: RmsNorm::new(h, eps, vb.pp("post_attention_layernorm"))?,
        })
    }

    fn forward(&self, xs: &Tensor, cos: &Tensor, sin: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let h = (xs
            + self
                .attn
                .forward(&self.input_ln.forward(xs)?, cos, sin, mask)?)?;
        let ff = self.mlp.forward(&self.post_attn_ln.forward(&h)?)?;
        Ok((h + ff)?)
    }
}

pub struct Qwen3Embedding {
    cfg: Config,
    tokenizer: Tokenizer,
    table: TokenTable,
    layers: Vec<QwenLayer>,
    norm: RmsNorm,
    device: Device,
    dtype: DType,
    batch_size: usize,
    max_tokens: usize,
}

impl Qwen3Embedding {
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
        let mut tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
        let max_tokens = cfg.max_position_embeddings.min(8192);
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: max_tokens.saturating_sub(1),
                ..Default::default()
            }))
            .map_err(anyhow::Error::msg)?;
        let ckpt = Checkpoint::new(&dir.join("model.safetensors"))?;
        let vb = ckpt.var_builder(dtype, device)?;
        let act = Activation::from_config(&cfg.hidden_act)?;
        let layers_vb = vb.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(QwenLayer::new(&cfg, act, layers_vb.pp(i))?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;
        drop(vb);
        let table = ckpt.token_table("embed_tokens.weight", cfg.vocab_size, cfg.hidden_size)?;
        Ok(Self {
            cfg,
            tokenizer,
            table,
            layers,
            norm,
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
                max_length: n - 1,
                ..Default::default()
            }))
            .map_err(anyhow::Error::msg)?;
        Ok(self)
    }

    pub fn tokenize_with_eos(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(anyhow::Error::msg)?;
        let mut ids = enc.get_ids().to_vec();
        if ids.last().copied() != Some(self.cfg.eos_token_id) {
            if ids.len() >= self.max_tokens {
                ids.truncate(self.max_tokens - 1);
            }
            ids.push(self.cfg.eos_token_id);
        }
        Ok(ids)
    }
}

impl Encoder for Qwen3Embedding {
    type Image = ();

    fn dim(&self) -> usize {
        self.cfg.hidden_size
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
        Pooling::LastToken
    }

    fn preprocess(&self, _img: &image::DynamicImage) -> Result<()> {
        bail!("qwen3-embedding is text-only")
    }

    fn forward_images(&self, _batch: &[()], _prompt: Option<&str>) -> Result<Hidden> {
        bail!("qwen3-embedding is text-only")
    }

    fn forward_texts(&self, batch: &[&str], prompt: Option<&str>) -> Result<Hidden> {
        let p = prompt.unwrap_or("");
        let mut ids_list = Vec::with_capacity(batch.len());
        for t in batch {
            ids_list.push(self.tokenize_with_eos(&format!("{p}{t}"))?);
        }
        let s = ids_list.iter().map(Vec::len).max().context("empty batch")?;
        let h = self.cfg.hidden_size;
        let mut rows = Vec::with_capacity(batch.len());
        let mut lengths = Vec::with_capacity(batch.len());
        for mut ids in ids_list {
            let len = ids.len();
            if len < s {
                ids.resize(s, self.cfg.eos_token_id);
            }
            let raw = self.table.rows(&ids)?;
            let word = Tensor::from_vec(raw, (s, h), &self.device)?.to_dtype(self.dtype)?;
            rows.push(word);
            lengths.push(len);
        }
        let mut xs = Tensor::stack(&rows, 0)?;
        let (cos, sin) = rope::tables_1d(
            s,
            self.cfg.head_dim,
            self.cfg.rope_theta,
            self.dtype,
            &self.device,
        )?;
        let mask = causal_padding_mask(&lengths, s, None, &self.device)?;
        for layer in &self.layers {
            xs = layer.forward(&xs, &cos, &sin, &mask)?;
        }
        let states = self.norm.forward(&xs)?.to_dtype(DType::F32)?;
        Ok(Hidden { states, lengths })
    }
}

pub fn resolve_model_dir(model: &str) -> Result<std::path::PathBuf> {
    model_dir(model, revision(model), &MODEL_FILES, true)
}

pub fn cached_model_dir(model: &str) -> Option<std::path::PathBuf> {
    model_dir(model, revision(model), &MODEL_FILES, false).ok()
}

fn revision(model: &str) -> &'static str {
    if model == MODEL_ID {
        MODEL_REVISION
    } else {
        "main"
    }
}
