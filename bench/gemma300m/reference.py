# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "torch==2.11.*",
#   "transformers==5.22.2",
#   "sentence-transformers==6.3.0",
#   "numpy==2.*",
# ]
# ///
"""Reference google/embeddinggemma-300m embeddings for the Rust Stage-0 parity test.

Requires Hugging Face access to google/embeddinggemma-300m (`hf auth login`).
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
REF_DIR = HERE / "ref"
MODEL = os.environ.get("GEMMA300M_MODEL", "unsloth/embeddinggemma-300m")
TEXTS = [
    "What causes the northern lights?",
    "Hysteresis keeps a system in its prior state after the cause reverses.",
    " ".join(
        f"Paragraph {i}: positive feedback amplifies small deviations into a second stable basin."
        for i in range(40)
    ),
]
PROMPTS = {"query": "task: search result | query: ", "document": "title: none | text: "}


def main() -> None:
    torch.set_num_threads(int(os.environ.get("REF_THREADS", "4")))
    REF_DIR.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(MODEL, device="cpu", model_kwargs={"dtype": torch.float32})
    model.eval()
    (REF_DIR / "texts.json").write_text(json.dumps({"texts": TEXTS}, indent=2, ensure_ascii=False) + "\n")
    for key, prompt in PROMPTS.items():
        vecs = model.encode(TEXTS, prompt=prompt, batch_size=2, convert_to_numpy=True, normalize_embeddings=True)
        np.asarray(vecs, dtype="<f4").tofile(REF_DIR / f"texts_{key}.f32")
        print(f"{key}: shape={vecs.shape} dtype={vecs.dtype}")


if __name__ == "__main__":
    main()
