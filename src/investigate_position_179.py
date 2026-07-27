"""
investigate_position_179.py — Is position 179's frequent top-10 appearance
(42.1% of variants, see validate_zinc_site.py) a residual attribution
artifact like position 297, or a genuine "local structural sensitivity"
effect — i.e., does attribution at 179 rise specifically when a mutation
lands *near* it (176-181, the zinc-binding/adjacent zone), decaying with
distance, rather than being roughly constant everywhere like 297 was?

Two checks:
  1. Hidden-state norm diagnostic at position 179 (same method as
     diagnose_artifact.py) on wild-type, a real distant mutant, and an
     unrelated random sequence — rules out a pure "massive activation."
  2. Correlation between corrected attribution AT position 179 and the
     distance from the actual mutated position to 179. A genuine local
     effect should show attribution decaying with distance; a
     297-style artifact should show no relationship (roughly flat,
     high everywhere regardless of distance).

Run locally:
    python src/investigate_position_179.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "facebook/esm2_t12_35M_UR50D"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VARIANTS_CSV = DATA_DIR / "processed" / "tp53_variants.csv"
ATTR_NPZ = DATA_DIR / "processed" / "tp53_attributions.npz"

FLAGGED_POSITION = 179


def hidden_state_norms(seq, tokenizer, model):
    inputs = tokenizer(seq, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    norms = torch.stack([h[0].norm(dim=-1) for h in out.hidden_states])
    return norms


def report_norms(label, seq, tokenizer, model):
    norms = hidden_state_norms(seq, tokenizer, model)
    final = norms[-1]
    flagged = final[FLAGGED_POSITION].item()
    median = final[1:-1].median().item()
    print(f"  {label}: final-layer norm at {FLAGGED_POSITION} = {flagged:.1f} "
          f"(median = {median:.1f}, ratio = {flagged/median:.2f}x)")


def main():
    variants = pd.read_csv(VARIANTS_CSV)
    attr_data = np.load(ATTR_NPZ)
    attribution = attr_data["position_attribution"]
    variation_ids = attr_data["variation_id"]
    assert (variation_ids == variants["variation_id"].to_numpy()).all()

    abs_attr = np.abs(attribution)
    corrected = abs_attr - abs_attr.mean(axis=0, keepdims=True)

    print("=== Part 1: hidden-state norm check at position 179 ===")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).eval()

    wt_seq = variants["wt_seq"].iloc[0]
    # a real mutant far away from 179 (>100 residues away)
    far_row = variants[(variants["position"] - FLAGGED_POSITION).abs() > 100].iloc[0]

    rng = np.random.default_rng(0)
    amino_acids = list("ACDEFGHIKLMNPQRSTVWY")
    random_seq = "".join(rng.choice(amino_acids, size=len(wt_seq)))

    report_norms("Wild-type", wt_seq, tokenizer, model)
    report_norms(f"Real mutant far from 179 (pos {int(far_row['position'])})", far_row["mut_seq"], tokenizer, model)
    report_norms("Unrelated random sequence", random_seq, tokenizer, model)
    print()

    print("=== Part 2: does attribution at 179 decay with distance from the mutation? ===")
    attr_at_179 = corrected[:, FLAGGED_POSITION - 1]
    distance = (variants["position"] - FLAGGED_POSITION).abs().to_numpy()

    corr = np.corrcoef(attr_at_179, distance)[0, 1]
    print(f"Pearson correlation(attribution at 179, |distance to mutation|): {corr:.3f}")
    print("(negative = decays with distance -> genuine local effect; "
          "near zero = flat regardless of distance -> artifact, like position 297)\n")

    bins = [(0, 5), (5, 20), (20, 50), (50, 100), (100, 400)]
    print(f"{'distance range':<16}{'n':>6}{'mean attr @179':>18}{'in top-10 rate':>18}")
    for lo, hi in bins:
        mask = (distance > lo) & (distance <= hi)
        if mask.sum() == 0:
            continue
        subset = attr_at_179[mask]
        order_hits = []
        for i in np.where(mask)[0]:
            order = np.argsort(-corrected[i])[:10] + 1
            order_hits.append(FLAGGED_POSITION in order)
        print(f"{lo}-{hi:<12}{mask.sum():>6}{subset.mean():>18.3f}{np.mean(order_hits):>17.1%}")

    print("\nBy label:")
    for lbl in [0, 1]:
        mask = variants["label"].to_numpy() == lbl
        print(f"  label={lbl}: mean attr @179 = {attr_at_179[mask].mean():.3f}, "
              f"mean distance to 179 = {distance[mask].mean():.1f}")


if __name__ == "__main__":
    main()
