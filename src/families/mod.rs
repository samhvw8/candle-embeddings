//! Model families. Each one composes the core blocks and writes only its config, weight map and
//! layer graph (`.okf/recipes/adding-an-encoder-family.md`).

pub mod embeddinggemma2;
pub mod embeddinggemma300m;
pub mod multilingual_e5;
pub mod qwen3_embedding;
