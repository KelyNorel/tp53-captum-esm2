# tp53-captum-esm2
### Interpretable Pathogenicity Prediction from Frozen ESM2 Embeddings, Validated Against Known Protein Structure

Trains a linear probe on frozen ESM2 protein-language-model embeddings to classify
TP53 missense variants as pathogenic or benign (ClinVar labels), then uses Captum
Integrated Gradients to ask *which residues drove that prediction* — and checks
whether the answer lines up with TP53's experimentally characterized DNA-binding
domain (UniProt).

---

## The Problem

A linear probe on top of a frozen protein language model can often separate
pathogenic from benign variants reasonably well. But a probe that predicts well
isn't the same as a probe that's looking at the right biology — it could be
picking up on some spurious correlate (amino acid identity, position bias, etc.)
that happens to track pathogenicity in this dataset without reflecting anything
mechanistic about TP53 function.

This project doesn't stop at accuracy. It asks Captum's Integrated Gradients which
sequence positions the probe actually relied on for each variant, then checks those
positions against TP53's known DNA-binding domain (residues 102–292, UniProt
P04637) and established mutation hotspots (R175, R245, R248, R249, R273, R282) —
closing the loop from "the model predicts well" to "the model predicts well *for
a biologically sane reason*."

---

## Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Gene | TP53 | Best-characterized DNA-binding domain of any cancer gene — a clean, well-documented target to validate attributions against, unlike BRCA1/2 (larger, more VUS-heavy) |
| Protein change parsing | Parsed from the `Variation` HGVS string (`NM_000546.6(TP53):c.1179C>G (p.Asp393Glu)`), not the `Protein change` column | The `Protein change` column lists the same substitution renumbered across multiple TP53 transcripts (comma-separated, ambiguous); the `Variation` field ties the residue number unambiguously to NM_000546/NP_000537 — the canonical isoform matching UniProt P04637 (393 aa) |
| Label filtering | Only variant-level `Classification` values that are unambiguously Pathogenic/Likely pathogenic or Benign/Likely benign | ClinVar's search filters at the submission (RCV) level, but the `Classification` column aggregates all submitters per variant — a variant can pass the RCV-level filter and still show "Conflicting classifications" at the variant level. Re-filtered explicitly rather than trusting the search alone (dropped 590 of 1,019 rows on this basis) |
| Reference sequence validation | Every parsed wild-type residue is checked against UniProt P04637 before use | 0 mismatches across 385 variants — confirms the transcript/isoform choice above is correct, not assumed |
| ESM2 model size | `esm2_t12_35M_UR50D` (35M params) | Same reasoning as [esm-variant-agent](https://github.com/KelyNorel/esm-variant-agent): small enough to run fast on a laptop CPU, plenty of capacity for a single 393-aa protein |
| Embedding feature | Mean-pooled mutant-sequence embedding | Tested against `mutant − wild-type` delta embedding; both gave *identical* CV performance (see Results) — expected, since wild-type is constant across all variants, so after standardization the two feature sets are affine-equivalent. Kept as a documented sanity check, not a finding |
| Attribution baseline | ESM2 `<mask>` token embedding at every position | Standard choice for masked-LM-pretrained models — attribution is measured relative to "no information about this residue," which is what `<mask>` represents during pretraining |

---

## Data Sources

| Source | Content | Access |
|---|---|---|
| [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) | TP53 missense variants, search: `TP53[gene] AND "missense variant"[molecular consequence] AND (Pathogenic[Clinical significance] OR Benign[Clinical significance])` — 1,019 rows exported as tabular text | Downloaded manually (see Setup) |
| [UniProt P04637](https://www.uniprot.org/uniprotkb/P04637) | Canonical TP53 sequence (393 aa) + DNA-binding domain / region annotations | Downloaded manually / fetched via REST API |

Not tracked in git: none — the ClinVar export and UniProt annotations are small
text files and are committed directly (`data/raw/`), since this is a portfolio
project meant to run end-to-end from a clone.

---

## Results So Far

**Dataset:** 1,019 ClinVar missense variants → 385 clean, labeled variants after
filtering (232 pathogenic, 153 benign).

**Linear probe (frozen ESM2 embeddings, 5-fold stratified CV):**

| Feature | Accuracy | ROC-AUC |
|---|---|---|
| Majority-class baseline | 0.603 | — |
| Mutant embedding (mean-pooled) | 0.771 | 0.806 |
| Delta embedding (mutant − wild-type) | 0.771 | 0.806 |

The probe clearly beats baseline. Whether it's looking at biologically sane
positions to get there is the open question this project is built to answer —
see Captum attribution + domain validation below (in progress).

---

## Status

🚧 In progress. Done: data pipeline, ESM2 embeddings, linear probe. Running now:
Captum Integrated Gradients attribution across all 385 variants. Next: validate
attributions against the DNA-binding domain, build the Streamlit explorer, finish
this README with the full narrative and figures.

---

## Setup

```bash
git clone https://github.com/KelyNorel/tp53-captum-esm2.git
cd tp53-captum-esm2
pyenv virtualenv 3.11 captum
pyenv activate captum
pip install -r requirements.txt
```

### Download the data manually

1. Go to [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/), search:
   `TP53[gene] AND "missense variant"[molecular consequence] AND (Pathogenic[Clinical significance] OR Benign[Clinical significance])`
   → Download → Tabular (text) → save as `data/raw/clinvar_tp53_missense.csv`
2. Go to [UniProt P04637](https://www.uniprot.org/uniprotkb/P04637/entry) →
   Sequence → download FASTA → save as `data/raw/P04637.fasta`

### Run the pipeline

```bash
python src/data_prep.py        # ClinVar + UniProt -> data/processed/tp53_variants.csv
python src/embeddings.py       # ESM2 embeddings -> data/processed/tp53_embeddings.npz
python src/probe.py            # linear probe -> models/linear_probe.joblib
python src/attribution.py      # Captum Integrated Gradients -> data/processed/tp53_attributions.npz
python src/validate_domain.py  # attribution vs. DNA-binding domain validation
streamlit run app.py           # interactive explorer
```

---

## Stack

- **ESM2** (`facebook/esm2_t12_35M_UR50D`) — frozen protein language model
- **Captum** — Integrated Gradients attribution
- **scikit-learn** — linear probe (logistic regression)
- **HuggingFace Transformers, PyTorch** — model loading and inference
- **Streamlit** — interactive variant explorer
- **ClinVar, UniProt** — labels and biological ground truth

---

## Project Structure

```
tp53-captum-esm2/
├── data/
│   ├── raw/              # ClinVar export, UniProt FASTA + domain annotations
│   └── processed/        # cleaned variant dataset, embeddings, attributions
├── models/                # trained linear probe + CV results
├── src/
│   ├── data_prep.py       # ClinVar + UniProt -> labeled variant dataset
│   ├── embeddings.py      # ESM2 embeddings (frozen)
│   ├── probe.py           # linear probe, cross-validated
│   ├── attribution.py     # Captum Integrated Gradients
│   └── validate_domain.py # attribution vs. known DNA-binding domain
├── notebooks/
├── figures/
├── app.py                 # Streamlit explorer
├── requirements.txt
└── README.md
```

---

**Author:** Raquel (Kely) Norel, PhD — [LinkedIn](https://www.linkedin.com/in/raquel-norel) · [Google Scholar](https://scholar.google.com/citations?user=_7vMqI4AAAAJ&hl=en)
