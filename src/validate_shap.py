"""
validate_shap.py — Cross-validate the Captum Integrated Gradients finding
(Key Finding #1: raw attribution dominated by a fixed, never-mutated
position) using a second, independently-implemented attribution method:
SHAP's GradientExplainer.

Why this is a meaningful cross-check, not just "try another library":
GradientExplainer implements Expected Gradients (Erion et al. 2019), which
is mathematically Integrated Gradients averaged over a *distribution* of
random baselines drawn from real data, instead of Captum's single fixed
baseline (`<mask>` at every position, used in attribution.py). If the
position-297 artifact is caused specifically by picking one arbitrary fixed
baseline, using a randomized background of real sequences instead might
make it disappear. If the SAME artifact still shows up here, that's strong
evidence it's a general property of gradient-based attribution on this
task (single-point mutation over a shared 393-aa backbone) — not a quirk of
Captum's baseline choice.

Run locally (needs `pip install shap`). Do a quick smoke test first:
    python src/validate_shap.py --limit 10

Then the fuller run (default 60 variants explained against a 20-sequence
background; GradientExplainer is slower than a single IG pass per example,
so this uses a subsample rather than all 385):
    python src/validate_shap.py
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "facebook/esm2_t12_35M_UR50D"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
VARIANTS_CSV = DATA_DIR / "processed" / "tp53_variants.csv"
OUT_CSV = DATA_DIR / "processed" / "shap_validation_summary.csv"

N_BACKGROUND = 20
N_TEST_DEFAULT = 60
SEED = 0


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class ESM2ProbeModel(nn.Module):
    """Same wrapper as attribution.py: ESM2 encoder + mean pooling + the
    linear probe folded into one affine layer, but here it takes only
    inputs_embeds — attention_mask is baked in as a fixed buffer, since
    every sequence in this dataset is the same length (no padding needed),
    which keeps this a single-input model (what shap.GradientExplainer
    expects)."""

    def __init__(self, esm_model, scaler, logreg, attention_mask):
        super().__init__()
        self.esm = esm_model
        w = logreg.coef_[0] / scaler.scale_
        b = logreg.intercept_[0] - float((logreg.coef_[0] * scaler.mean_ / scaler.scale_).sum())
        self.register_buffer("w", torch.tensor(w, dtype=torch.float32))
        self.register_buffer("b", torch.tensor(b, dtype=torch.float32))
        self.register_buffer("attention_mask", attention_mask)

    def forward(self, inputs_embeds):
        mask = self.attention_mask.expand(inputs_embeds.shape[0], -1)
        outputs = self.esm(inputs_embeds=inputs_embeds, attention_mask=mask)
        pooled = mean_pool(outputs.last_hidden_state, mask)
        logit = pooled @ self.w + self.b
        return logit.unsqueeze(-1)


def build_model(attention_mask):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    esm_model = AutoModel.from_pretrained(MODEL_NAME).eval()
    probe = joblib.load(MODEL_DIR / "linear_probe.joblib")
    scaler = probe.named_steps["standardscaler"]
    logreg = probe.named_steps["logisticregression"]
    model = ESM2ProbeModel(esm_model, scaler, logreg, attention_mask).eval()
    return tokenizer, model


def get_inputs_embeds(seq, tokenizer, embedding_layer):
    inputs = tokenizer(seq, return_tensors="pt")
    return embedding_layer(inputs["input_ids"]).detach(), inputs["attention_mask"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=N_TEST_DEFAULT,
                         help="number of variants to explain (smoke test: try --limit 10 first)")
    parser.add_argument("--nsamples", type=int, default=50,
                         help="SHAP GradientExplainer samples per explanation (lower = faster, noisier)")
    args = parser.parse_args()

    variants = pd.read_csv(VARIANTS_CSV)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    esm_model_tmp = AutoModel.from_pretrained(MODEL_NAME).eval()
    embedding_layer = esm_model_tmp.embeddings.word_embeddings
    _, attention_mask = get_inputs_embeds(variants["mut_seq"].iloc[0], tokenizer, embedding_layer)

    tokenizer, model = build_model(attention_mask)
    embedding_layer = model.esm.embeddings.word_embeddings

    rng = np.random.default_rng(SEED)
    all_idx = np.arange(len(variants))
    rng.shuffle(all_idx)
    background_idx = all_idx[:N_BACKGROUND]
    test_idx = all_idx[N_BACKGROUND:N_BACKGROUND + args.limit]

    print(f"Building background from {N_BACKGROUND} real variant sequences...")
    background_embeds = torch.cat(
        [get_inputs_embeds(variants["mut_seq"].iloc[i], tokenizer, embedding_layer)[0] for i in background_idx],
        dim=0,
    )

    explainer = shap.GradientExplainer(model, background_embeds)

    rows = []
    for count, i in enumerate(test_idx, 1):
        row = variants.iloc[i]
        x, _ = get_inputs_embeds(row["mut_seq"], tokenizer, embedding_layer)
        shap_values = explainer.shap_values(x, nsamples=args.nsamples)

        per_token = np.array(shap_values).squeeze().sum(axis=-1)
        per_residue = per_token[1:-1]  # drop <cls>/<eos>

        order = np.argsort(-np.abs(per_residue))
        top1 = int(order[0]) + 1

        rows.append({
            "variation_id": row["variation_id"],
            "position": row["position"],
            "label": row["label"],
            "shap_top1_position": top1,
        })
        print(f"  [{count}/{len(test_idx)}] variant at position {row['position']} -> SHAP top-1: {top1}")

    result = pd.DataFrame(rows)
    result.to_csv(OUT_CSV, index=False)

    vals, counts = np.unique(result["shap_top1_position"], return_counts=True)
    dominant = int(vals[counts.argmax()])
    frac = counts.max() / len(result)

    print(f"\n=== SHAP (Expected Gradients) diagnostic, n={len(result)} ===")
    print(f"Most common SHAP top-1 position: {dominant} ({counts.max()}/{len(result)} = {frac:.1%})")
    print(f"Unique top-1 positions used: {len(vals)} / {len(result)} tested")
    print(f"Reminder: Captum/IG (fixed <mask> baseline) had position 297 as top-1 in 384/385 (99.7%)")
    print(f"\nSaved -> {OUT_CSV}")


if __name__ == "__main__":
    main()
