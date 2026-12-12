# candle-embeddings

Image and text embeddings in Rust, without Python. candle-embeddings runs multimodal **EmbeddingGemma 2** (`google/embeddinggemma-2`) and lightweight text-only embedding families (**multilingual-e5-small**, **EmbeddingGemma 300m**, **Qwen3-Embedding-0.6B**) on [candle](https://github.com/huggingface/candle), producing normalized embeddings on Apple GPUs (Metal), NVIDIA GPUs (CUDA), or the CPU.

- **Same vectors as the official pipeline.** In f32, on 15 test images and 26 text inputs, the
  minimum cosine against sentence-transformers is 1.000000 on Metal and on the CPU
  ([parity](.okf/design/embeddinggemma2.md#parity)).
- **Up to 1.8x faster than sentence-transformers** on the same GPU, and faster in every setting
  measured. RTX 3060, bf16: 9.67 images/s against 5.41 at batch 1, 10.31 against 9.25 at batch 8
  ([benchmarks](#benchmarks)).
- **Fits a 16 GB Mac.** At batch 8, candle-embeddings peaks at 3.75 GB on Metal; sentence-transformers on MPS
  runs out of memory.
- **No network by default.** It reads models from the local Hugging Face cache. Downloading is an
  opt-in feature.

> Version 0.1. Not on crates.io yet: depend on the git repository. The API may change.
> No model weights are included; see [model terms](#license-and-credit).

## Contents

[Quickstart](#quickstart) ·
[Choosing a dtype](#choosing-a-dtype) ·
[Benchmarks](#benchmarks) ·
[Cargo features](#cargo-features) ·
[Limits](#limits) ·
[Docs](#docs) ·
[License](#license-and-credit)

## Quickstart

**1. Get the model once.** The default build never downloads. Fetch the pinned revision with the
`hf` CLI:

```sh
hf download google/embeddinggemma-2 --revision 914f7f89142e33e77833254d9c9b90c3cef7303b
```

candle-embeddings reads `HF_HUB_CACHE`, else `$HF_HOME/hub` (default `~/.cache/huggingface/hub`). When the
model is missing, the error names this command. To download on a cache miss instead, turn on the
`download` feature.

**2. Add the crate.**

```toml
[dependencies]
candle-embeddings = { git = "https://github.com/samhvw8/candle-embeddings" }               # CPU, plus Metal on macOS
# candle-embeddings = { git = "https://github.com/samhvw8/candle-embeddings", features = ["cuda"] }  # plus CUDA
candle-core = "0.11.1"                                                            # for Device
```

**3. Embed.**

```rust
use candle_core::Device;
use candle_embeddings::Encoder;
use candle_embeddings::families::embeddinggemma2::{EmbeddingGemma2, MODEL_ID, prompts};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::new_metal(0)?; // or Device::Cpu, or Device::new_cuda(0)? (feature cuda)
    let model = EmbeddingGemma2::load(MODEL_ID, &device)?; // f32: the exact path

    // Images: no prompt. Texts: a task prompt from `prompts`.
    let images = model.embed_image_paths(&["cat.jpg", "dog.png"], None)?; // 768-d unit vectors
    let query = model.embed_texts(&["a cat on a sofa"], Some(prompts::SEARCH_QUERY))?;

    // Unit vectors: the dot product is the cosine similarity.
    let score: f32 = images[0].iter().zip(&query[0]).map(|(a, b)| a * b).sum();
    println!("cat.jpg vs query: {score:.3}");
    Ok(())
}
```

**Prompts.** The model card says to pass images without a prefix. Texts take a task prefix:
`prompts::SEARCH_QUERY`, `DOCUMENT`, `CLUSTERING`, `CLASSIFICATION` or `SENTENCE_SIMILARITY`.

Other entry points:

| Call | Use it to |
|---|---|
| `EmbeddingGemma2::load(model, &device)` | Load from a Hugging Face id or a local directory with `config.json`, `tokenizer.json` and `model.safetensors` |
| `load_with(model, &device, dtype)` | Pick the dtype (see below) |
| `with_batch_size(n)` | Set inputs per forward pass (default 1) |
| `with_max_soft_tokens(n)` | Trade image detail for speed: 70, 140, 280 (default), 560 or 1120 tokens per image. 70 runs 4.3x faster on an M1 Pro; vectors differ from 280, so use one budget per index ([token budget](.okf/design/embeddinggemma2.md#vision-token-budget)) |
| `embed_images(&[DynamicImage], prompt)` | Embed decoded images |
| `preprocess(&img)`, then `embed_preprocessed(&[Patches], prompt)` | Preprocess on the CPU on another thread while the GPU runs the previous batch |
| `candle_embeddings::open_image(path)` | Open an image and apply its EXIF orientation |

## Choosing a dtype

f32 is the default and the exact path. Cosine against the f32 CPU reference, on 15 images and 26
texts ([dtype](.okf/design/embeddinggemma2.md#dtype)):

| dtype | Image cosine, min | M1 Pro, images/s (batch 4) | M1 Pro, peak memory | Use it when |
|---|---|---|---|---|
| f32 | 1.000000 | 1.55 | 3.07 GB | You need the reference vectors (default) |
| bf16 | 0.999784 | 1.59 | 1.39 GB | Memory is tight on a Mac, or you want speed on CUDA (with `flash-attn`) |
| f16 | 0.999950 | 1.81 | 2.02 GB | Not recommended: the model card warns that activations can exceed the f16 range. A non-finite output fails the batch |

On an RTX 3060, bf16 with FlashAttention-2 gave a minimum image cosine of 0.999816
([recipe, step 5](.okf/recipes/adding-an-encoder-family.md#stage-1-speed-in-order)).

## Benchmarks

candle-embeddings embeds images 1.03x to 1.79x faster than sentence-transformers, the official pipeline, on
every GPU and dtype measured, with the same vectors. Setup: the same GPU and public test images,
end to end (decode, preprocess, model). **Images per second, higher is better**, at batch 1 /
batch 8.

| Hardware, dtype | Baseline: sentence-transformers | candle-embeddings | Faster by | Source |
|---|---|---|---|---|
| RTX 3060, bf16 | 5.41 / 9.25 | **9.67 / 10.31** (with `flash-attn`) | **1.79x / 1.11x** | [recipe, step 5](.okf/recipes/adding-an-encoder-family.md#stage-1-speed-in-order) |
| RTX 3060, f32 | 2.85 / 3.17 | **3.24 / 3.28** | **1.14x / 1.03x** | [throughput](.okf/design/embeddinggemma2.md#throughput) |
| M1 Pro, f32 | 0.98 / out of memory (MPS); 0.16 / 0.21 (CPU) | **1.43 / 1.45** (Metal) | **1.46x** / runs where MPS does not | [throughput](.okf/design/embeddinggemma2.md#throughput) |

Against the baseline:

- **Memory:** 3.75 GB peak at batch 8 in f32 on an M1 Pro. sentence-transformers on MPS reaches
  11.9 GB, swaps and runs out of memory ([throughput](.okf/design/embeddinggemma2.md#throughput)).
- **Vectors:** identical in f32, minimum cosine 1.000000 ([parity](.okf/design/embeddinggemma2.md#parity)).

Where the CUDA lead comes from: FlashAttention-2 in the vision tower. It took the crate's own bf16 path
from 3.79 / 3.86 to 9.67 / 10.31 images/s, and cut its peak GPU memory at batch 8 from 3.35 to
0.98 GiB ([recipe, step 5](.okf/recipes/adding-an-encoder-family.md#stage-1-speed-in-order)).

**Large batches narrow the gap.** From batch 1 to 8, sentence-transformers bf16 gains 71% and
candle-embeddings gains 7%, because one image (about 2,300 tokens) already fills the GPU for candle-embeddings. Batches
above 8 are not measured. Other processes shared the M1 Pro GPU during its runs, so treat those
rates as a floor.

## Cargo features

| Feature | Effect |
|---|---|
| (none on macOS) | candle's Metal backend is always on; there is no `metal` feature |
| `cuda` | candle's CUDA backend |
| `flash-attn` | FlashAttention-2 for bf16 and f16 attention on CUDA (sm_80+, implies `cuda`). Needs `nvcc`, `CUDA_COMPUTE_CAP` and network access for CUTLASS. The first build took 18 minutes on a 2x Xeon box |
| `download` | Fetch a model that is not in the local cache (`hf-hub`). Off by default: it adds an HTTP and TLS stack, 395 dependencies instead of 220 ([decision](.okf/decisions/model-cache.md)) |

## Supported families

| Family | Model | Type | Dim | Metal f32 Stage-0 parity | Doc |
|---|---|---|---|---|---|
| `embeddinggemma2` | `google/embeddinggemma-2` | Vision + Text | 768 | `min cos 1.000000` | [`.okf/design/embeddinggemma2.md`](.okf/design/embeddinggemma2.md) |
| `multilingual_e5` | `intfloat/multilingual-e5-small` | Text | 384 | `min cos 1.000000`, `max \|diff\| 1.79e-7` | [`.okf/design/text-families.md`](.okf/design/text-families.md) |
| `qwen3_embedding` | `Qwen/Qwen3-Embedding-0.6B` | Text | 1024 | `min cos 1.000000`, `max \|diff\| 4.81e-7` | [`.okf/design/text-families.md`](.okf/design/text-families.md) |
| `embeddinggemma300m` | `google/embeddinggemma-300m` (`unsloth/embeddinggemma-300m`) | Text | 768 | `min cos 1.000000`, `max \|diff\| 2.83e-7` | [`.okf/design/text-families.md`](.okf/design/text-families.md) |

## Limits

- **Not on crates.io.** Depend on the git repository.
- **No model weights included.** EmbeddingGemma 2 weights are subject to Google's Gemma terms.
- **Tested hardware:** Metal on an M1 Pro, CUDA on one RTX 3060 (Linux). Other GPUs and Windows
  are untested.
- **bf16 and f16 are not exact.** f32 is the only path that matches the reference.
- **FlashAttention covers the vision tower only.** The text encoder (masks, head_dim 512) runs the
  plain attention path.
- Rust only: no language bindings.

## Docs

| To | Read |
|---|---|
| Understand the crate and its modules | [`.okf/getting-started.md`](.okf/getting-started.md) |
| See the `Encoder` trait and the shared blocks | [`.okf/design/encoder-core.md`](.okf/design/encoder-core.md) |
| See how EmbeddingGemma 2 works: inputs, preprocessing, parity, throughput | [`.okf/design/embeddinggemma2.md`](.okf/design/embeddinggemma2.md) |
| See the text-only families: E5, Qwen3-Embedding, EmbeddingGemma 300m | [`.okf/design/text-families.md`](.okf/design/text-families.md) |
| Add a model family: exact first, then the speed steps with measured gains | [`.okf/recipes/adding-an-encoder-family.md`](.okf/recipes/adding-an-encoder-family.md) |
| Know why downloading is opt-in | [`.okf/decisions/model-cache.md`](.okf/decisions/model-cache.md) |

To cluster the vectors, see [emeans](https://github.com/samhvw8/emeans).

## Development

```sh
mise run check                                  # fmt, clippy -D warnings (default and download), tests
uv run --script bench/gemma/reference.py        # parity fixtures from sentence-transformers (CPU, f32)
mise run exact                                  # the exactness gate (needs the cached model and the fixtures)
cargo run --release --example parity -- metal f32 4
```

`cargo test` runs a smoke test that skips when the model or the fixtures are missing.

## License and credit

MIT OR Apache-2.0, at your option ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).

- The model architecture follows the reference implementation in Hugging Face transformers
  (Apache-2.0). The vision tower keeps the structure of candle's `gemma4` module.
- EmbeddingGemma 2 weights are not included. They are subject to Google's
  [Gemma terms of use](https://ai.google.dev/gemma/terms).
- The parity test images are scikit-image sample data (public domain or CC0). The reference script
  generates them; the repository does not store them.

See [NOTICE](NOTICE).
