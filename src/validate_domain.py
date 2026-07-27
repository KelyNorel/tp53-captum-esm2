"""
validate_domain.py — Biological validation of Captum attributions against
TP53's known DNA-binding domain (UniProt P04637, residues 102-292) and
established mutation hotspots.

DIAGNOSTIC FINDING THIS SCRIPT STARTS WITH:
Raw |attribution| profiles are dominated by a single fixed position (297)
in 384/385 variants, regardless of where the actual mutation is or what
it is. Position 297 sits just outside the DNA-binding domain, in the
disordered linker (UniProt: disordered region 282-325), and isn't a
metal-coordinating or otherwise structurally special residue in TP53.
A position with uniformly huge attribution *independent of the input* is
the signature of a "massive activation" / attention-sink-like artifact
documented in transformer interpretability literature (e.g. Sun et al.
2024, "Massive Activations in Large Language Models") — not a real
biological signal. No single fixed residue should dominate every
variant's prediction regardless of which residue is actually mutated.

FIX: baseline-correct each position by its mean |attribution| across the
full dataset before ranking. This removes any input-independent constant
bias (like position 297's) and isolates the part of the attribution
that's specific to each variant. All validation below uses this
corrected (baseline-subtracted) attribution, not the raw one.

Also reports the DBD-enrichment check split by whether the mutation
itself falls inside or outside the DBD — if attribution still
concentrates in the DBD for variants mutated *outside* it, that's
stronger evidence the model has picked up on the domain structurally,
rather than just trivially pointing at wherever the sequence changed.

Run locally:
    python src/validate_domain.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
VARIANTS_CSV = DATA_DIR / "processed" / "tp53_variants.csv"
ATTR_NPZ = DATA_DIR / "processed" / "tp53_attributions.npz"
DOMAINS_JSON = RAW_DIR / "uniprot_domains.json"
OUT_CSV = DATA_DIR / "processed" / "attribution_validation.csv"
OUT_JSON = DATA_DIR / "processed" / "domain_validation_summary.json"


def main():
    variants = pd.read_csv(VARIANTS_CSV)
    attr_data = np.load(ATTR_NPZ)
    attribution = attr_data["position_attribution"]  # (N, L)
    variation_ids = attr_data["variation_id"]
    assert (variation_ids == variants["variation_id"].to_numpy()).all()

    domains = json.loads(DOMAINS_JSON.read_text())
    dbd_start = dbd_end = None
    for feat in domains["features"]:
        if feat["type"] == "DNA binding domain":
            dbd_start, dbd_end = feat["start"], feat["end"]
    assert dbd_start is not None, "DNA binding domain not found in uniprot_domains.json"
    seq_len = domains["length"]
    hotspots = set(domains["known_hotspots"])

    n, L = attribution.shape
    abs_attr = np.abs(attribution)

    # ---- Diagnostic: raw top-1 position degeneracy ----
    raw_top1 = abs_attr.argmax(axis=1) + 1  # 1-indexed
    vals, counts = np.unique(raw_top1, return_counts=True)
    dominant_pos = int(vals[counts.argmax()])
    dominant_frac = counts.max() / n
    print("=== Raw attribution diagnostic ===")
    print(f"Most common top-1 position: {dominant_pos} "
          f"({counts.max()}/{n} = {dominant_frac:.1%} of variants)")
    if dominant_frac > 0.5:
        print("-> Flagged as artifact (dominates >50% of variants regardless "
              "of mutation site). Applying baseline correction.\n")

    # ---- Baseline correction ----
    position_baseline = abs_attr.mean(axis=0)  # (L,)
    corrected = abs_attr - position_baseline[None, :]

    corrected_top1 = corrected.argmax(axis=1) + 1
    vals2, counts2 = np.unique(corrected_top1, return_counts=True)
    print("=== Corrected attribution diagnostic ===")
    print(f"Most common corrected top-1 position: {vals2[counts2.argmax()]} "
          f"({counts2.max()}/{n} = {counts2.max()/n:.1%})")
    print(f"Unique corrected top-1 positions used across dataset: {len(vals2)} / {L}\n")

    # ---- Per-variant validation using corrected attribution ----
    rows = []
    for i, row in variants.iterrows():
        corr = corrected[i]
        order = np.argsort(-corr)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, L + 1)

        mut_pos0 = row["position"] - 1
        top1_pos = int(order[0]) + 1
        mut_in_dbd = dbd_start <= row["position"] <= dbd_end

        rows.append({
            "variation_id": row["variation_id"],
            "label": row["label"],
            "mut_position": row["position"],
            "mut_in_dbd": mut_in_dbd,
            "mut_is_hotspot": row["position"] in hotspots,
            "corrected_attr_at_mut_pos": float(corr[mut_pos0]),
            "corrected_rank_of_mut_pos": int(ranks[mut_pos0]),
            "top1_corrected_position": top1_pos,
            "top1_in_dbd": dbd_start <= top1_pos <= dbd_end,
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUT_CSV, index=False)

    # ---- Aggregate stats ----
    dbd_frac_of_seq = (dbd_end - dbd_start + 1) / seq_len
    top1_in_dbd_rate = result["top1_in_dbd"].mean()
    median_rank = result["corrected_rank_of_mut_pos"].median()
    frac_mut_in_top10 = (result["corrected_rank_of_mut_pos"] <= 10).mean()

    by_label = result.groupby("label").agg(
        n=("variation_id", "count"),
        top1_in_dbd_rate=("top1_in_dbd", "mean"),
        median_rank_of_mut_pos=("corrected_rank_of_mut_pos", "median"),
        frac_mut_in_top10=("corrected_rank_of_mut_pos", lambda x: (x <= 10).mean()),
    )

    # key check: does DBD attribution hold up even when the mutation
    # itself is OUTSIDE the DBD? (controls for the trivial "attribution
    # near the mutation" explanation)
    by_mut_location = result.groupby("mut_in_dbd").agg(
        n=("variation_id", "count"),
        top1_in_dbd_rate=("top1_in_dbd", "mean"),
    )

    summary = {
        "n_variants": int(n),
        "dbd_range": [dbd_start, dbd_end],
        "dbd_fraction_of_sequence": dbd_frac_of_seq,
        "top1_corrected_position_in_dbd_rate": float(top1_in_dbd_rate),
        "expected_rate_if_random": float(dbd_frac_of_seq),
        "median_rank_of_mutated_position": float(median_rank),
        "fraction_mutated_position_in_top10": float(frac_mut_in_top10),
        "by_label": by_label.to_dict(orient="index"),
        "by_mutation_location": {str(k): v for k, v in by_mut_location.to_dict(orient="index").items()},
        "raw_attribution_artifact": {
            "dominant_position": dominant_pos,
            "fraction_of_variants": float(dominant_frac),
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))

    print("=== Domain validation summary ===")
    print(f"DBD spans {dbd_start}-{dbd_end} ({dbd_frac_of_seq:.1%} of the {seq_len}-aa sequence)")
    print(f"Top-1 corrected-attribution position falls inside DBD in "
          f"{top1_in_dbd_rate:.1%} of variants (vs {dbd_frac_of_seq:.1%} expected by chance)")
    print(f"Median rank of the actual mutated position: {median_rank:.0f} / {L}")
    print(f"Mutated position is in the corrected top-10 attributed positions "
          f"in {frac_mut_in_top10:.1%} of variants\n")
    print("By label (pathogenic=1 / benign=0):")
    print(by_label)
    print("\nBy whether the mutation itself falls inside the DBD "
          "(controls for the trivial 'attribution follows the mutation' explanation):")
    print(by_mut_location)
    print(f"\nSaved -> {OUT_CSV}")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
