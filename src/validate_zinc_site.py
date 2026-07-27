"""
validate_zinc_site.py — A sharper, stricter version of the DBD validation.

The DNA-binding domain (102-292) is ~half of TP53 (191/393 residues) — "top-1
attribution lands somewhere in there" is a fairly easy bar to clear. This
script checks something much more specific and falsifiable: does corrected
attribution converge on the exact 4 residues that coordinate TP53's single
structural zinc ion (Cys176, His179, Cys238, Cys242 — Cho et al. 1994,
PDB 1TUP)? Random chance of >=1 of these 4 exact positions appearing in a
random top-10 out of 393 is only ~10%.

Uses the already-computed baseline-corrected attribution matrix (no new
model runs needed) from validate_domain.py.

Run locally:
    python src/validate_zinc_site.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VARIANTS_CSV = DATA_DIR / "processed" / "tp53_variants.csv"
ATTR_NPZ = DATA_DIR / "processed" / "tp53_attributions.npz"

ZINC_BINDING_RESIDUES = [176, 179, 238, 242]  # Cys176, His179, Cys238, Cys242
TOP_K = 10


def main():
    variants = pd.read_csv(VARIANTS_CSV)
    attr_data = np.load(ATTR_NPZ)
    attribution = attr_data["position_attribution"]
    variation_ids = attr_data["variation_id"]
    assert (variation_ids == variants["variation_id"].to_numpy()).all()

    n, seq_len = attribution.shape
    abs_attr = np.abs(attribution)
    corrected = abs_attr - abs_attr.mean(axis=0, keepdims=True)

    # random-chance baseline: P(>=1 of 4 exact residues in a random top-K of seq_len)
    from math import comb
    chance = 1 - comb(seq_len - len(ZINC_BINDING_RESIDUES), TOP_K) / comb(seq_len, TOP_K)

    hits = []
    for i, row in variants.iterrows():
        order = np.argsort(-corrected[i])[:TOP_K] + 1  # 1-indexed top-K positions
        hit = any(z in order for z in ZINC_BINDING_RESIDUES)
        hits.append({
            "variation_id": row["variation_id"],
            "label": row["label"],
            "mut_position": row["position"],
            "mut_is_zinc_residue": row["position"] in ZINC_BINDING_RESIDUES,
            "zinc_site_in_top10": hit,
        })
    result = pd.DataFrame(hits)

    # exclude variants that directly mutate a zinc-binding residue itself
    # (trivial: of course attribution is high exactly where the sequence changed)
    non_trivial = result[~result["mut_is_zinc_residue"]]

    print(f"Zinc-binding residues: {ZINC_BINDING_RESIDUES}")
    print(f"Random chance of >=1 hit in a random top-{TOP_K}: {chance:.1%}\n")

    print(f"All variants (n={len(result)}): "
          f"{result['zinc_site_in_top10'].mean():.1%} have a zinc-site residue in top-{TOP_K}")
    print(f"Excluding variants that mutate the zinc site itself (n={len(non_trivial)}): "
          f"{non_trivial['zinc_site_in_top10'].mean():.1%}")

    print("\nBy label (excluding trivial self-mutations):")
    print(non_trivial.groupby("label")["zinc_site_in_top10"].agg(["mean", "count"]))

    out_path = DATA_DIR / "processed" / "zinc_site_validation.csv"
    result.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
