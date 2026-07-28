"""
attribution_multi_baseline.py — The third leg of the comparison: fix the
position-297 artifact from *within* Captum itself, using only
`IntegratedGradients` (not `GradientShap`, which is just SHAP's Expected
Gradients under a Captum name — see README Key Finding #3 for why that
wouldn't demonstrate anything distinct from validate_shap.py).

Instead: run Captum's IntegratedGradients once per (test variant, background
sequence) pair, using each of N_BACKGROUND real mutant sequences as a
separate fixed baseline (one at a time, to keep memory bounded — the first
version of this script batched all baselines together and got OOM-killed),
then average the resulting attributions across baselines for each test
variant. This is a manual implementation of Expected Gradients using
nothing but Captum's own IG primitive — same library, same algorithm class
(gradient path integral) as attribution.py, just a different, Captum-native
baseline strategy (many real baselines, averaged, instead of one fixed
`<mask>` baseline).

Three-way comparison this produces (see README):
  1. attribution.py            — Captum IntegratedGradients, single <mask> baseline
  2. validate_shap.py          — shap.GradientExplainer, real-sequence background
  3. this script               — Captum IntegratedGradients, N real baselines averaged

Run locally. Smoke test first (should take roughly N_BACKGROUND x as long
per variant as attribution.py, since it's N_BACKGROUND sequential IG calls):
    python src/attribution_multi_baseline.py --limit 5

Then a fuller run:
    python src/attribution_multi_baseline.py --limit 30
"""

import argparse
import gc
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
OUT_CSV = DATA_DIR / "processed" / "multi_baseline_validation_summary.csv"

N_BACKGROUND = 10  # reduced from 20 to keep runtime/memory reasonable
N_TEST_DEFAULT = 30
N_STEPS = 30
SEED = 0


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class ESM2ProbeModel(nn.Module):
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


def get_inputs_embeds(seq, tokenizer, embedding_layer):
    inputs = tokenizer(seq, return_tensors="pt")
    return embedding_layer(inputs["input_ids"]).detach(), inputs["attention_mask"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=N_TEST_DEFAULT,
                         help="number of variants to explain (smoke test: try --limit 5 first)")
    parser.add_argument("--n_background", type=int, default=N_BACKGROUND,
                         help="number of real-sequence baselines to average over")
    args = parser.parse_args()

    variants = pd.read_csv(VARIANTS_CSV)
    tokenizer, model = build_model()
    embedding_layer = model.esm.embeddings.word_embeddings
    ig = IntegratedGradients(model)

    _, attention_mask = get_inputs_embeds(variants["mut_seq"].iloc[0], tokenizer, embedding_layer)

    rng = np.random.default_rng(SEED)
    all_idx = np.arange(len(variants))
    rng.shuffle(all_idx)
    background_idx = all_idx[: args.n_background]
    test_idx = all_idx[args.n_background : args.n_background + args.limit]

    print(f"Precomputing {args.n_background} real-sequence baseline embeddings...")
    baseline_embeds_list = [
        get_inputs_embeds(variants["mut_seq"].iloc[i], tokenizer, embedding_layer)[0]
        for i in background_idx
    ]

    rows = []
    for row_i in tqdm(test_idx, desc="Attributing (multi-baseline)"):
        row = variants.iloc[row_i]
        x, _ = get_inputs_embeds(row["mut_seq"], tokenizer, embedding_layer)

        # loop over baselines ONE AT A TIME (batch size 1) and average —
        # keeps memory identical to attribution.py's per-call footprint,
        # just repeated N_BACKGROUND times, instead of one huge batched call
        acc = None
        for baseline in baseline_embeds_list:
            attributions = ig.attribute(
                x,
                baselines=baseline,
                additional_forward_args=(attention_mask,),
                n_steps=N_STEPS,
            )
            per_token = attributions.sum(dim=-1).squeeze(0).detach()
            acc = per_token if acc is None else acc + per_token
            del attributions, per_token
        per_token_avg = (acc / len(baseline_embeds_list)).numpy()
        per_residue = per_token_avg[1:-1]

        order = np.argsort(-np.abs(per_residue))
        top1 = int(order[0]) + 1

        rows.append({
            "variation_id": row["variation_id"],
            "position": row["position"],
            "label": row["label"],
            "multi_baseline_top1_position": top1,
        })
        gc.collect()

    result = pd.DataFrame(rows)
    result.to_csv(OUT_CSV, index=False)

    vals, counts = np.unique(result["multi_baseline_top1_position"], return_counts=True)
    dominant = int(vals[counts.argmax()])
    frac = counts.max() / len(result)

    print(f"\n=== Captum IG, multi-baseline (N={args.n_background}) diagnostic, n={len(result)} ===")
    print(f"Most common top-1 position: {dominant} ({counts.max()}/{len(result)} = {frac:.1%})")
    print(f"Unique top-1 positions used: {len(vals)} / {len(result)} tested")
    print("Reminder: Captum/IG single <mask> baseline had position 297 as top-1 in 384/385 (99.7%)")
    print(f"\nSaved -> {OUT_CSV}")


if __name__ == "__main__":
    main()
