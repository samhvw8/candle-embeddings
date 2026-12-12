//! Multilingual E5 (`intfloat/multilingual-e5-small`) text embeddings.
//!
//! BERT-architecture multilingual encoder (118M params, 384-d, 512 context) with mean pooling
//! and L2 normalization (`prompts::QUERY` = `"query: "`, `prompts::PASSAGE` = `"passage: "`).
//!
//! Own code: BERT config, weight map (`embeddings.*`, `encoder.layer.*`), learned absolute
//! position + token-type embeddings, and two-linear MLP (`intermediate.dense` -> `Activation` ->
//! `output.dense`). Core blocks skipped and why:
//! - `rope.rs`: BERT uses learned absolute `position_embeddings`, not rotary embeddings.
//! - `GatedMlp` (`mlp.rs`): BERT uses an ungated two-linear feed-forward block (it still uses
//!   `mlp::Activation::from_config`).
//! - `preprocess.rs`: text-only family (`Image = ()`).

pub mod config;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Linear, VarBuilder};
use tokenizers::Tokenizer;

use crate::attention::{attention, heads_first, padding_mask};
use crate::mlp::Activation;
use crate::norm::LayerNorm;
use crate::weights::{Checkpoint, TokenTable, linear_with_bias, model_dir};
use crate::{Encoder, Hidden, Pooling};

pub use config::Config;

pub const EMBED_DIM: usize = 384;
pub const MODEL_ID: &str = "intfloat/multilingual-e5-small";
pub const MODEL_REVISION: &str = "614241f622f53c4eeff9890bdc4f31cfecc418b3";
pub const DEFAULT_BATCH_SIZE: usize = 8;
const MODEL_FILES: [&str; 3] = ["config.json", "tokenizer.json", "model.safetensors"];

pub mod prompts {
    pub const QUERY: &str = "query: ";
    pub const PASSAGE: &str = "passage: ";
}

struct BertAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    out_dense: Linear,
    out_ln: LayerNorm,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl BertAttention {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let (h, nh, hd) = (cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim());
        let s = vb.pp("self");
        let o = vb.pp("output");
        Ok(Self {
            query: linear_with_bias(h, h, s.pp("query"))?,
            key: linear_with_bias(h, h, s.pp("key"))?,
            value: linear_with_bias(h, h, s.pp("value"))?,
            out_dense: linear_with_bias(h, h, o.pp("dense"))?,
            out_ln: LayerNorm::new(h, cfg.layer_norm_eps, o.pp("LayerNorm"))?,
            num_heads: nh,
            head_dim: hd,
            scale: 1.0 / (hd as f64).sqrt(),
        })
    }

    fn forward(&self, xs: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let split = |t: Tensor| t.reshape((b, s, self.num_heads, self.head_dim));
        let q = (heads_first(&split(self.query.forward(xs)?)?)? * self.scale)?;
        let k = heads_first(&split(self.key.forward(xs)?)?)?;
        let v = heads_first(&split(self.value.forward(xs)?)?)?;
        let ctx = attention(&q, &k, &v, Some(mask))?
            .transpose(1, 2)?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        Ok(self
            .out_ln
            .forward(&(self.out_dense.forward(&ctx)? + xs)?)?)
    }
}

struct BertLayer {
    attn: BertAttention,
    inter: Linear,
    out_dense: Linear,
    out_ln: LayerNorm,
    act: Activation,
}

impl BertLayer {
    fn new(cfg: &Config, act: Activation, vb: VarBuilder) -> Result<Self> {
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
        let out = vb.pp("output");
        Ok(Self {
            attn: BertAttention::new(cfg, vb.pp("attention"))?,
            inter: linear_with_bias(h, i, vb.pp("intermediate").pp("dense"))?,
            out_dense: linear_with_bias(i, h, out.pp("dense"))?,
            out_ln: LayerNorm::new(h, cfg.layer_norm_eps, out.pp("LayerNorm"))?,
            act,
        })
    }

    fn forward(&self, xs: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let h = self.attn.forward(xs, mask)?;
        let ff = self.act.apply(&self.inter.forward(&h)?)?;
        let ff = self.out_dense.forward(&ff)?;
        Ok(self.out_ln.forward(&(ff + h)?)?)
    }
}

pub struct MultilingualE5 {
    cfg: Config,
    tokenizer: Tokenizer,
    table: TokenTable,
    pos_embed: Tensor,
    type_embed_zero: Tensor,
    emb_ln: LayerNorm,
    layers: Vec<BertLayer>,
    device: Device,
    dtype: DType,
    batch_size: usize,
}

impl MultilingualE5 {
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
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: cfg.max_position_embeddings,
                ..Default::default()
            }))
            .map_err(anyhow::Error::msg)?;
        let ckpt = Checkpoint::new(&dir.join("model.safetensors"))?;
        let vb = ckpt.var_builder(dtype, device)?;
        let emb_vb = vb.pp("embeddings");
        let pos_embed = emb_vb.get(
            (cfg.max_position_embeddings, cfg.hidden_size),
            "position_embeddings.weight",
        )?;
        let type_table = emb_vb.get(
            (cfg.type_vocab_size, cfg.hidden_size),
            "token_type_embeddings.weight",
        )?;
        let type_embed_zero = type_table.narrow(0, 0, 1)?;
        let emb_ln = LayerNorm::new(cfg.hidden_size, cfg.layer_norm_eps, emb_vb.pp("LayerNorm"))?;
        let act = Activation::from_config(&cfg.hidden_act)?;
        let enc_vb = vb.pp("encoder").pp("layer");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(BertLayer::new(&cfg, act, enc_vb.pp(i))?);
        }
        drop(vb);
        let table = ckpt.token_table(
            "embeddings.word_embeddings.weight",
            cfg.vocab_size,
            cfg.hidden_size,
        )?;
        Ok(Self {
            cfg,
            tokenizer,
            table,
            pos_embed,
            type_embed_zero,
            emb_ln,
            layers,
            device: device.clone(),
            dtype,
            batch_size: DEFAULT_BATCH_SIZE,
        })
    }

    pub fn with_batch_size(mut self, n: usize) -> Self {
        self.batch_size = n.max(1);
        self
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(anyhow::Error::msg)?;
        Ok(enc.get_ids().to_vec())
    }
}

impl Encoder for MultilingualE5 {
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
        Pooling::Mean
    }

    fn preprocess(&self, _img: &image::DynamicImage) -> Result<()> {
        bail!("multilingual-e5 is text-only")
    }

    fn forward_images(&self, _batch: &[()], _prompt: Option<&str>) -> Result<Hidden> {
        bail!("multilingual-e5 is text-only")
    }

    fn forward_texts(&self, batch: &[&str], prompt: Option<&str>) -> Result<Hidden> {
        let p = prompt.unwrap_or("");
        let mut ids_list = Vec::with_capacity(batch.len());
        for t in batch {
            ids_list.push(self.tokenize(&format!("{p}{t}"))?);
        }
        let s = ids_list.iter().map(Vec::len).max().context("empty batch")?;
        let h = self.cfg.hidden_size;
        let mut rows = Vec::with_capacity(batch.len());
        let mut lengths = Vec::with_capacity(batch.len());
        for mut ids in ids_list {
            let len = ids.len();
            if len < s {
                ids.resize(s, self.cfg.pad_token_id);
            }
            let raw = self.table.rows(&ids)?;
            let word = Tensor::from_vec(raw, (s, h), &self.device)?.to_dtype(self.dtype)?;
            rows.push(word);
            lengths.push(len);
        }
        let word = Tensor::stack(&rows, 0)?;
        let pos = self.pos_embed.narrow(0, 0, s)?.unsqueeze(0)?;
        let tok_type = self.type_embed_zero.unsqueeze(0)?;
        let mut xs = self
            .emb_ln
            .forward(&word.broadcast_add(&pos)?.broadcast_add(&tok_type)?)?;
        let mask = padding_mask(&lengths, s, None, &self.device)?;
        for layer in &self.layers {
            xs = layer.forward(&xs, &mask)?;
        }
        let states = xs.to_dtype(DType::F32)?;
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
