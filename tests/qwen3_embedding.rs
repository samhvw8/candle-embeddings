//! Qwen3 Embedding (`Qwen/Qwen3-Embedding-0.6B`) Stage-0 parity test against
//! `bench/qwen3/reference.py` (CPU f32 sentence-transformers).

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device};
use candle_embeddings::Encoder;
use candle_embeddings::exact::{self, RefTexts, TextSpec};
use candle_embeddings::families::qwen3_embedding::{
    EMBED_DIM, MODEL_ID, Qwen3Embedding, cached_model_dir, prompts,
};

const TEXT_PROMPTS: &[(&str, Option<&str>)] = &[
    ("document", Some(prompts::DOCUMENT)),
    ("query", Some(prompts::SEARCH_QUERY)),
];

fn spec() -> TextSpec<'static> {
    TextSpec {
        fixtures: Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/qwen3"),
        text_prompts: TEXT_PROMPTS,
    }
}

fn device() -> Device {
    let asked = std::env::var("EMEANS_ENCODER_DEVICE").ok();
    match asked.as_deref() {
        Some("cpu") => Device::Cpu,
        Some("metal") | None if cfg!(target_os = "macos") => Device::new_metal(0)
            .expect("Metal expected on macOS; set EMEANS_ENCODER_DEVICE=cpu for CPU"),
        Some("metal") => panic!("EMEANS_ENCODER_DEVICE=metal needs macOS"),
        None => Device::Cpu,
        Some(other) => panic!("EMEANS_ENCODER_DEVICE must be cpu or metal, got {other}"),
    }
}

fn skipped(why: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "\nSKIPPED qwen3_embedding test: {why}");
}

fn load(dtype: DType) -> Option<Qwen3Embedding> {
    let Some(dir) = cached_model_dir(MODEL_ID) else {
        skipped(&format!("{MODEL_ID} is not in the HF cache"));
        return None;
    };
    if !spec().available() {
        skipped("no reference outputs (run bench/qwen3/reference.py)");
        return None;
    }
    Some(Qwen3Embedding::load_with(dir.to_str().unwrap(), &device(), dtype).unwrap())
}

#[test]
fn smoke() {
    let Some(emb) = load(DType::F32) else { return };
    let dir = spec().fixtures;
    let ids_map: HashMap<String, Vec<u32>> =
        serde_json::from_str(&std::fs::read_to_string(dir.join("ref/token_ids.json")).unwrap())
            .unwrap();
    let texts: RefTexts =
        serde_json::from_str(&std::fs::read_to_string(dir.join("ref/texts.json")).unwrap())
            .unwrap();
    let got_ids = emb
        .tokenize_with_eos(&format!("{}{}", prompts::SEARCH_QUERY, texts.texts[0]))
        .unwrap();
    assert_eq!(got_ids, ids_map["query_0"]);

    let want = exact::read_f32(&dir.join("ref/texts_query.f32")).unwrap();
    let got = emb
        .embed_texts(&[texts.texts[0].as_str()], Some(prompts::SEARCH_QUERY))
        .unwrap()
        .remove(0);
    let c = exact::cosine(&got, &want[..EMBED_DIM]);
    assert!(c >= exact::F32_MIN_COSINE, "cosine {c}");
}

#[test]
#[ignore = "loads Qwen3-Embedding-0.6B and runs Stage-0 parity across batch 1 and batch 4"]
fn full_parity() {
    let Some(emb) = load(DType::F32) else {
        panic!("full_parity needs cached {MODEL_ID} and bench/qwen3/ref");
    };
    let rep1 = exact::run_text(&emb.with_batch_size(1), &spec(), true).unwrap();
    println!("batch 1: {}", rep1.summary());
    rep1.check_f32().unwrap();

    let emb4 = load(DType::F32).unwrap().with_batch_size(4);
    let rep4 = exact::run_text(&emb4, &spec(), false).unwrap();
    println!("batch 4: {}", rep4.summary());
    rep4.check_f32().unwrap();
}
