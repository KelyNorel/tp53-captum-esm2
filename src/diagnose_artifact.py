"""
diagnose_artifact.py — Investigate WHY position 297 dominates raw Captum
attribution in 384/385 TP53 variants (see validate_domain.py).

Hypothesis: this is a "massive activation" — a fixed position/dimension
in the transformer's hidden states with an anomalously large norm that
is *independent of the input sequence content*, documented in transformer
interpretability literature (Sun et al. 2024, "Massive Activations in
Large Language Models"; related to the "attention sink" phenomenon,
Xiao et al. 2023). If true, we'd expect:

  1. Position 297 (token index 298, after the <cls> token) to have an
     outlier-large hidden-state norm compared to neighboring positions,
     in the final layer.
  2. That outlier to be concentrated in a small number of hidden
     dimensions (not spread evenly across all 480).
  3. The same position to show an outlier norm even on a *completely
     different, unrelated* sequence — proving it's architectural/
     positional, not driven by which amino acids are actually there.
  4. Tracing across layers to see which layer the anomaly first appears in.

Run locally:
    python src/diagnose_artifact.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "facebook/esm2_t12_35M_UR50D"
VARIANTS_CSV = Path(__file__).resolve().parent.parent / "data" / "processed" / "tp53_variants.csv"
FLAGGED_POSITION = 297  # 1-indexed, from validate_domain.py's diagnostic


def hidden_state_norms(seq, tokenizer, model):
    """Returns (n_layers+1, seq_len_with_specials) tensor of per-position
    L2 norms of the hidden state at every layer (embeddings + each
    transformer block)."""
    inputs = tokenizer(seq, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    # out.hidden_states: tuple of (1, L, D), one per layer incl. embeddings
    norms = torch.stack([h[0].norm(dim=-1) for h in out.hidden_states])
    return norms, inputs["input_ids"][0]


def report_for_sequence(label, seq, tokenizer, model):
    print(f"\n--- {label} (length {len(seq)}) ---")
    norms, input_ids = hidden_state_norms(seq, tokenizer, model)
    final_layer_norms = norms[-1]  # (seq_len_with_specials,)

    # token index for FLAGGED_POSITION (protein position p -> token index p,
    # since index 0 is <cls>)
    tok_idx = FLAGGED_POSITION
    if tok_idx >= len(final_layer_norms) - 1:
        print(f"  (sequence too short to contain position {FLAGGED_POSITION}, skipping)")
        return

    flagged_norm = final_layer_norms[tok_idx].item()
    median_norm = final_layer_norms[1:-1].median().item()  # exclude cls/eos
    max_norm, max_idx = final_layer_norms[1:-1].max(dim=0)
    print(f"  Final-layer norm at position {FLAGGED_POSITION}: {flagged_norm:.1f}")
    print(f"  Median final-layer norm (all other positions): {median_norm:.1f}")
    print(f"  Ratio: {flagged_norm / median_norm:.1f}x")
    print(f"  Overall max-norm position in this sequence: "
          f"{max_idx.item() + 1} (norm={max_norm.item():.1f})")

    # which layer does the anomaly first appear in?
    per_layer_at_flagged = norms[:, tok_idx]
    per_layer_median = norms[:, 1:-1].median(dim=1).values
    ratio_by_layer = (per_layer_at_flagged / per_layer_median).numpy()
    print("  Ratio (flagged position norm / median norm) by layer:")
    for i, r in enumerate(ratio_by_layer):
        marker = "  <-- emerges here" if i > 0 and r > 3 and ratio_by_layer[i - 1] <= 3 else ""
        print(f"    layer {i:2d}: {r:5.2f}x{marker}")


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).eval()

    variants = pd.read_csv(VARIANTS_CSV)
    wt_seq = variants["wt_seq"].iloc[0]

    # 1) real wild-type TP53
    report_for_sequence("Wild-type TP53 (P04637)", wt_seq, tokenizer, model)

    # 2) a real mutant, arbitrary
    report_for_sequence("A random TP53 mutant", variants["mut_seq"].iloc[0], tokenizer, model)

    # 3) a completely unrelated, biologically meaningless sequence of the
    #    same length (random amino acids) -- tests whether the anomaly is
    #    positional/architectural rather than content-driven
    rng = np.random.default_rng(0)
    amino_acids = list("ACDEFGHIKLMNPQRSTVWY")
    random_seq = "".join(rng.choice(amino_acids, size=len(wt_seq)))
    report_for_sequence("Unrelated random-sequence control", random_seq, tokenizer, model)

    # 4) which hidden dimensions carry the outlier at the flagged position?
    inputs = tokenizer(wt_seq, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    final_hidden = out.hidden_states[-1][0]  # (seq_len, 480)
    flagged_vec = final_hidden[FLAGGED_POSITION]
    abs_vals = flagged_vec.abs()
    top_dims = torch.topk(abs_vals, 5)
    print(f"\n--- Top 5 hidden dimensions by magnitude at position {FLAGGED_POSITION} "
          f"(wild-type) ---")
    for val, idx in zip(top_dims.values, top_dims.indices):
        # compare to the same dimension's typical magnitude across all other positions
        dim_median = final_hidden[1:-1, idx].abs().median().item()
        print(f"  dim {idx.item():3d}: value={val.item():8.2f}  "
              f"(median |value| at this dim across sequence: {dim_median:.2f}, "
              f"ratio {val.item()/dim_median:.1f}x)")


if __name__ == "__main__":
    main()
