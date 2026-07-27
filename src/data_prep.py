"""
data_prep.py — Parse ClinVar TP53 missense export and build a clean,
labeled variant dataset with wild-type / mutant sequences.

Input:
    data/raw/clinvar_tp53_missense.csv   (tab-separated despite the .csv name —
                                           ClinVar's "Tabular (text)" export)
    data/raw/P04637.fasta                 (UniProt canonical TP53 sequence, 393 aa)

Output:
    data/processed/tp53_variants.csv

Key design decisions (see README for rationale):
  1. The protein change is parsed from the `Variation` column, e.g.
     "NM_000546.6(TP53):c.1179C>G (p.Asp393Glu)". This ties the residue
     numbering unambiguously to transcript NM_000546 / NP_000537, which is
     the canonical isoform matching UniProt P04637 (393 aa). The separate
     `Protein change` column lists the same substitution renumbered across
     multiple TP53 transcripts (comma-separated) and is NOT used here
     because it's ambiguous which value maps to the canonical isoform.
  2. ClinVar's `Classification` column is a variant-level aggregate across
     all submitters and can read "Conflicting classifications of
     pathogenicity" even though our search restricted to Pathogenic/Benign
     at the submission (RCV) level. We re-filter here, keeping only
     variant-level classifications that are unambiguously pathogenic
     (Pathogenic, Likely pathogenic, Pathogenic/Likely pathogenic) or
     benign (Benign, Likely benign, Benign/Likely benign). Everything else
     (Conflicting, Uncertain significance, not provided) is dropped.
  3. Only single-residue substitutions are kept (drops intronic/UTR-only
     rows that were mistakenly swept in by the "missense variant" molecular
     consequence tag, and multi-residue delins).
"""

import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROC_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

CLINVAR_FILE = RAW_DIR / "clinvar_tp53_missense.csv"
FASTA_FILE = RAW_DIR / "P04637.fasta"

# 3-letter -> 1-letter amino acid code
AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}

PROTEIN_CHANGE_RE = re.compile(r"\(p\.([A-Za-z]{3})(\d+)([A-Za-z]{3})\)")

PATHOGENIC_LABELS = {
    "G: Pathogenic",
    "G: Likely pathogenic",
    "G: Pathogenic/Likely pathogenic",
    "G: Pathogenic/Likely pathogenic/Pathogenic, low penetrance",
}
BENIGN_LABELS = {
    "G: Benign",
    "G: Likely benign",
    "G: Benign/Likely benign",
}


def load_reference_sequence(fasta_path: Path) -> str:
    lines = fasta_path.read_text().splitlines()
    return "".join(l.strip() for l in lines if not l.startswith(">"))


def parse_variation(variation: str):
    m = PROTEIN_CHANGE_RE.search(variation)
    if not m:
        return None
    wt3, pos, mut3 = m.groups()
    if wt3 not in AA3_TO_1 or mut3 not in AA3_TO_1:
        return None
    return AA3_TO_1[wt3], int(pos), AA3_TO_1[mut3]


def label_from_classification(classification: str):
    if classification in PATHOGENIC_LABELS:
        return 1
    if classification in BENIGN_LABELS:
        return 0
    return None


def build_dataset() -> pd.DataFrame:
    df = pd.read_csv(CLINVAR_FILE, sep="\t")
    ref_seq = load_reference_sequence(FASTA_FILE)
    ref_len = len(ref_seq)

    records = []
    dropped = {"no_protein_change": 0, "ambiguous_label": 0, "ref_mismatch": 0, "out_of_range": 0}

    for _, row in df.iterrows():
        parsed = parse_variation(row["Variation"])
        if parsed is None:
            dropped["no_protein_change"] += 1
            continue
        wt_aa, pos, mut_aa = parsed

        label = label_from_classification(row["Classification"])
        if label is None:
            dropped["ambiguous_label"] += 1
            continue

        if pos < 1 or pos > ref_len:
            dropped["out_of_range"] += 1
            continue

        # sanity check: reference residue at this position must match
        # what ClinVar's HGVS says the wild-type residue is
        if ref_seq[pos - 1] != wt_aa:
            dropped["ref_mismatch"] += 1
            continue

        mut_seq = ref_seq[: pos - 1] + mut_aa + ref_seq[pos:]

        records.append(
            {
                "variation_id": row["Variation ID"],
                "vcv_accession": row["VCV accession"],
                "hgvs": row["Variation"],
                "position": pos,
                "wt_aa": wt_aa,
                "mut_aa": mut_aa,
                "wt_seq": ref_seq,
                "mut_seq": mut_seq,
                "clinvar_classification": row["Classification"],
                "review_status": row["Review status"],
                "label": label,  # 1 = pathogenic, 0 = benign
            }
        )

    out = pd.DataFrame(records).drop_duplicates(subset=["position", "wt_aa", "mut_aa", "label"])
    print("Dropped rows:", dropped)
    print("Final dataset:", out.shape)
    print(out["label"].value_counts().rename({1: "pathogenic", 0: "benign"}))
    return out


if __name__ == "__main__":
    dataset = build_dataset()
    out_path = PROC_DIR / "tp53_variants.csv"
    dataset.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")