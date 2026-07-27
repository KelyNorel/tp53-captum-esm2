"""
embeddings.py — Extract frozen ESM2 embeddings for TP53 variants.

Run locally:
    python src/embeddings.py

First run downloads facebook/esm2_t12_35M_UR50D (~150MB, cached in
~/.cache/huggingface after that). 35M params is plenty for a 393-aa
protein and runs in a couple of minutes on CPU for ~385 sequences.

For each variant we extract two pooled features (mean over all real
residue positions, excluding BOS/EOS tokens):
  - mut_embedding:   pooled embedding of the mutant sequence
  - delta_embedding: mut_embedding - wt_embedding
                      (wt computed once — wild-type sequence is identical
                      across all 385 variants, no need to re-embed it 385x)

Output: data/processed/tp53_embeddings.npz
    - variation_id      (N,)     int, joins back to tp53_variants.csv
    - mut_embeddings     (N, 480) float32
    - delta_embeddings   (N, 480) float32
    - wt_embedding       (480,)  float32
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "facebook/esm2_t12_35M_UR50D"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VARIANTS_CSV = DATA_DIR / "processed" / "tp53_variants.csv"
OUT_PATH = DATA_DIR / "processed" / "tp53_embeddings.npz"


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.no_grad()
def embed_sequence(seq, tokenizer, model, device):
    inputs = tokenizer(seq, return_tensors="pt").to(device)
    outputs = model(**inputs)
    pooled = mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
    return pooled.squeeze(0).cpu().numpy()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print(f"Loading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    df = pd.read_csv(VARIANTS_CSV)
    wt_seq = df["wt_seq"].iloc[0]
    assert (df["wt_seq"] == wt_seq).all(), "wt_seq should be identical across all rows"

    print("Embedding wild-type sequence (reference)...")
    wt_embedding = embed_sequence(wt_seq, tokenizer, model, device)

    mut_embeddings = []
    for seq in tqdm(df["mut_seq"], desc="Embedding mutant sequences"):
        mut_embeddings.append(embed_sequence(seq, tokenizer, model, device))
    mut_embeddings = np.stack(mut_embeddings)
    delta_embeddings = mut_embeddings - wt_embedding[None, :]

    np.savez(
        OUT_PATH,
        variation_id=df["variation_id"].to_numpy(),
        mut_embeddings=mut_embeddings,
        delta_embeddings=delta_embeddings,
        wt_embedding=wt_embedding,
    )
    print(f"Saved -> {OUT_PATH}  (mut_embeddings shape: {mut_embeddings.shape})")


if __name__ == "__main__":
    main()
