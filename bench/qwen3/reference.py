# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "torch==2.11.*",
#   "transformers==5.22.2",
#   "sentence-transformers==6.3.0",
#   "numpy==2.*",
# ]
# ///
"""Reference Qwen/Qwen3-Embedding-0.6B embeddings for the Rust Stage-0 parity test.

Runs the official sentence-transformers path on CPU in float32 and writes:
  bench/qwen3/ref/texts.json
  bench/qwen3/ref/texts_<key>.f32
  bench/qwen3/ref/token_ids.json
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
REF_DIR = HERE / "ref"
MODEL = "Qwen/Qwen3-Embedding-0.6B"
TEXTS = [
    "What causes the northern lights?",
    "Hysteresis keeps a system in its prior state after the cause reverses.",
    "Độ trễ khiến hệ thống giữ trạng thái cũ sau khi tác động ban đầu đã quay về mức nền.",
    "滞后效应使系统在外部条件恢复后仍保留历史路径的记忆。",
    " ".join(
        f"Paragraph {i}: positive feedback amplifies small deviations into a second stable basin "
        f"while a Schmitt trigger uses an intentional deadband to eliminate relay chatter."
        for i in range(18)
    ),
]
PROMPTS = {
    "document": "",
    "query": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
}


def main() -> None:
    torch.set_num_threads(int(os.environ.get("REF_THREADS", "4")))
    REF_DIR.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(MODEL, device="cpu", model_kwargs={"dtype": torch.float32})
    model.eval()
    sample_feats = model.preprocess([TEXTS[0]], prompt=PROMPTS["query"])
    (REF_DIR / "token_ids.json").write_text(
        json.dumps({"query_0": sample_feats["input_ids"][0].tolist()}, indent=2) + "\n"
    )
    (REF_DIR / "texts.json").write_text(json.dumps({"texts": TEXTS}, indent=2, ensure_ascii=False) + "\n")
    for key, prompt in PROMPTS.items():
        vecs = model.encode(TEXTS, prompt=prompt, batch_size=2, convert_to_numpy=True, normalize_embeddings=True)
        np.asarray(vecs, dtype="<f4").tofile(REF_DIR / f"texts_{key}.f32")
        print(f"{key}: shape={vecs.shape} dtype={vecs.dtype}")


if __name__ == "__main__":
    main()
