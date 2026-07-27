"""
attribution.py — Captum Integrated Gradients over the ESM2 + linear-probe
pipeline, to identify which TP53 residue positions drive the
pathogenicity prediction for each variant.

The frozen ESM2 encoder + mean pooling + the linear probe (StandardScaler
+ LogisticRegression, both folded into a single affine layer) are wrapped
into one differentiable torch module. Integrated Gradients then runs on
the continuous token embeddings (baseline = embedding of the ESM2 <mask>
token at every position — "what if we knew nothing about this residue").

Output:
    data/processed/tp53_attributions.npz
        - variation_id          (N,)
        - position_attribution  (N, 393) signed attribution per residue
                                  (sum of grad*input over the embedding dim)

    data/processed/attribution_summary.csv, per variant:
        - attribution_at_mut_pos: attribution score at the actual mutated position
        - rank_of_mut_pos: rank of that position among all 393 (1 = most attributed)
        - top1_attributed_position: single most-attributed residue in the sequence

Run locally. Do a quick smoke test first:
    python src/attribution.py --limit 10

Then the full run (~15-25 min on a laptop CPU for 385 variants, 30
integration steps each):
    python src/attribution.py
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "facebook/esm2_t12_35M_UR50D"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
VARIANTS_CSV = DATA_DIR / "processed" / "tp53_variants.csv"
OUT_NPZ = DATA_DIR / "processed" / "tp53_attributions.npz"
OUT_SUMMARY = DATA_DIR / "processed" / "attribution_summary.csv"

N_STEPS = 30


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class ESM2ProbeModel(nn.Module):
    """ESM2 encoder + mean pooling + linear probe, folded into one
    affine layer so Captum can backprop straight through to the input
    embeddings."""

    def __init__(self, esm_model, scaler, logreg):
        super().__init__()
        self.esm = esm_model
        w = logreg.coef_[0] / scaler.scale_
        b = logreg.intercept_[0] - float((logreg.coef_[0] * scaler.mean_ / scaler.scale_).sum())
        self.register_buffer("w", torch.tensor(w, dtype=torch.float32))
        self.register_buffer("b", torch.tensor(b, dtype=torch.float32))

    def forward(self, inputs_embeds, attention_mask):
        outputs = self.esm(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        pooled = mean_pool(outputs.last_hidden_state, attention_mask)
        logit = pooled @ self.w + self.b
        return logit.unsqueeze(-1)


def build_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    esm_model = AutoModel.from_pretrained(MODEL_NAME).eval()
    probe = joblib.load(MODEL_DIR / "linear_probe.joblib")
    scaler = probe.named_steps["standardscaler"]
    logreg = probe.named_steps["logisticregression"]
    model = ESM2ProbeModel(esm_model, scaler, logreg).eval()
    return tokenizer, model


def attribute_sequence(seq, tokenizer, model, ig):
    inputs = tokenizer(seq, return_tensors="pt")
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    embedding_layer = model.esm.embeddings.word_embeddings
    inputs_embeds = embedding_layer(input_ids).detach()

    baseline_ids = torch.full_like(input_ids, tokenizer.mask_token_id)
    baseline_embeds = embedding_layer(baseline_ids).detach()

    attributions = ig.attribute(
        inputs_embeds,
        baselines=baseline_embeds,
        additional_forward_args=(attention_mask,),
        n_steps=N_STEPS,
    )
    per_token = attributions.sum(dim=-1).squeeze(0)
    return per_token[1:-1].detach().numpy()  # drop <cls>/<eos>, keep len(seq)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=None,
        help="process only the first N variants (smoke test, not for final results)",
    )
    args = parser.parse_args()

    tokenizer, model = build_model()
    ig = IntegratedGradients(model)

    df = pd.read_csv(VARIANTS_CSV)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)

    seq_len = len(df["wt_seq"].iloc[0])
    all_attr = np.zeros((len(df), seq_len), dtype=np.float32)
    summary_rows = []

    for i, row in tqdm(df.iterrows(), total=len(df), desc="Attributing"):
        attr = attribute_sequence(row["mut_seq"], tokenizer, model, ig)
        all_attr[i] = attr

        abs_attr = np.abs(attr)
        order = np.argsort(-abs_attr)  # descending, most-attributed first
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)

        mut_pos_0idx = row["position"] - 1
        summary_rows.append({
            "variation_id": row["variation_id"],
            "position": row["position"],
            "label": row["label"],
            "attribution_at_mut_pos": float(attr[mut_pos_0idx]),
            "rank_of_mut_pos": int(ranks[mut_pos_0idx]),
            "top1_attributed_position": int(order[0]) + 1,
        })

    np.savez(OUT_NPZ, variation_id=df["variation_id"].to_numpy(), position_attribution=all_attr)
    pd.DataFrame(summary_rows).to_csv(OUT_SUMMARY, index=False)
    print(f"Saved -> {OUT_NPZ}")
    print(f"Saved -> {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
