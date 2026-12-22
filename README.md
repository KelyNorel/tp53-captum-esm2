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
| Attribution baseline | ESM2 `<mask>` token embedding at every position | **Not Captum's default** — if you don't pass `baselines` to `IntegratedGradients`, it defaults to an all-zeros tensor. We chose the `<mask>` token instead: a standard convention for masked-LM-pretrained models, since attribution is then measured relative to "no information about this residue," which is literally what `<mask>` represents during pretraining. As Key Finding #3 shows, this specific choice (mask vs. zero) likely wasn't the real issue — *any* single fixed baseline is a sample of size one, and either one probably would have produced some version of the position-297 artifact. Not tested directly, but the fix (multiple baselines, averaged) doesn't depend on which single baseline you'd have started from |

---

## Data Sources

| Source | Content | Access |
|---|---|---|
| [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) | TP53 missense variants, search: `TP53[gene] AND "missense variant"[molecular consequence] AND (Pathogenic[Clinical significance] OR Benign[Clinical significance])` — 1,019 rows exported as tabular text | Downloaded manually (see Setup) |
| [UniProt P04637](https://www.uniprot.org/uniprotkb/P04637) | Canonical TP53 sequence (393 aa) | Downloaded manually / fetched via REST API |
| [UniProt P04637](https://www.uniprot.org/uniprotkb/P04637#family_and_domains) — Family & Domains | DNA-binding domain annotation (residues 102–292), evidence-coded from [PMID 16793544](https://pubmed.ncbi.nlm.nih.gov/16793544/), [PMID 18996393](https://pubmed.ncbi.nlm.nih.gov/18996393/), [PMID 20364130](https://pubmed.ncbi.nlm.nih.gov/20364130/); also oligomerization domain (325–356) and disordered regions | Fetched via UniProt REST API (`fields=ft_domain,ft_dna_bind,ft_region`), saved as `data/raw/uniprot_domains.json`. Known hotspots (R175, R245, R248, R249, R273, R282) added from established TP53 mutation literature |
| Zinc-binding site (Cys176, His179, Cys238, Cys242) | Structural zinc ion coordination in the DBD, used for the stricter follow-up test | Cho Y, Gorina S, Jeffrey PD, Pavletich NP (1994) "Crystal structure of a p53 tumor suppressor-DNA complex: understanding tumorigenic mutations." *Science* 265(5170):346-355. [PMID 8023157](https://pubmed.ncbi.nlm.nih.gov/8023157/), structure [PDB 1TUP](https://www.rcsb.org/structure/1TUP) |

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

![ROC curve](figures/roc_curve.png)

The probe clearly beats baseline. Whether it's looking at biologically sane
positions to get there is the question the rest of this README answers.

---

## Key Finding #1 — The raw attribution was dominated by an artifact, not biology

Running Captum Integrated Gradients (baseline = ESM2's `<mask>` token embedding
at every position) on all 385 variants, the single most-attributed residue
(the "top-1" position) was **position 297 in 384 of 385 variants (99.7%)** —
regardless of where the actual mutation was. That's a red flag: no single fixed
residue should drive every prediction.

**Investigation ([`src/diagnose_artifact.py`](src/diagnose_artifact.py)):**
- Position 297 sits just outside the DNA-binding domain (which ends at 292), in
  a disordered linker region — not a metal-coordinating or otherwise special
  residue.
- Checked whether this was a ["massive activation"](https://arxiv.org/abs/2402.17762)-style
  artifact (an outlier hidden-state norm, input-independent) — **ruled out**.
  Position 297's final-layer hidden-state norm was completely unremarkable
  (1.0x the sequence median) across the wild-type sequence, a real mutant, and
  even a biologically meaningless random-amino-acid control sequence of the
  same length. No hidden dimension showed the outlier magnitude (100x+) the
  massive-activations literature reports.
- The real explanation: **position 297 is never mutated in this dataset (0/385
  variants)**. Its input embedding is essentially constant across every
  example. Integrated Gradients measures sensitivity along the path from a
  fixed baseline to the actual input — at a position whose "actual input" barely
  varies across the dataset, that fixed delta can still interact strongly with
  the network's sensitivity profile and produce a large, constant attribution
  score, unrelated to pathogenicity. Confirms: the *one* variant where top-1
  attribution wasn't 297 is the one that mutates position 295, two residues
  away — close enough to perturb 297's local context and break the invariance.

**Fix:** baseline-correct every position by its mean `|attribution|` across the
full dataset before ranking (`src/validate_domain.py`). This removes any
input-independent, constant-per-position bias. After correction, no single
position dominates (top-1 position varies across 203 of 393 residues; the most
common one appears in only 5.5% of variants) — a healthy, variant-specific
attribution profile.

![Artifact correction](figures/artifact_correction.png)

**Takeaway for anyone reusing IG-style attribution on single-point-mutation
tasks:** positions that are invariant across your dataset can still receive
large raw attribution simply due to how they interact with the network's
Jacobian along the baseline→input path — not because they're relevant to the
label. Worth checking for before trusting a top-attributed position.

---

## Key Finding #2 — Corrected attribution localizes to the mutation, but doesn't show independent domain-level understanding

With the artifact corrected, `src/validate_domain.py` checks whether attribution
lines up with the DNA-binding domain (102–292, 48.6% of the 393-aa sequence):

| Metric | Value |
|---|---|
| Top-1 attributed position falls inside DBD | 67.0% (vs. 48.6% expected by chance) |
| Median rank of the actual mutated position | 19 / 393 |
| Mutated position within corrected top-10 | 49.1% of variants |

That 67.0% vs. 48.6% looks like a clean win — until it's decomposed. Splitting
by whether the mutation itself falls inside the DBD:

| Mutation location | N | Top-1 attribution lands in DBD |
|---|---|---|
| Inside DBD | 260 | 98.1% |
| Outside DBD | 125 | 2.4% |

And splitting by label, controlling for mutation location:

| Mutation location | Benign | Pathogenic |
|---|---|---|
| Inside DBD | 97.7% | 98.2% |
| Outside DBD | 1.8% | 6.7% |

![Domain enrichment, confound-controlled](figures/domain_enrichment_controlled.png)

**Honest conclusion:** the apparent 92.2% (pathogenic) vs. 28.8% (benign)
domain-enrichment gap reported by label alone is *not* independent evidence
that the probe treats pathogenic and benign variants differently — it's
almost entirely inherited from real TP53 biology already baked into the
dataset: 93.5% of pathogenic variants here are located inside the DBD, vs.
only 28.1% of benign ones (well-established — that's where the hotspots are).
Once mutation location is held fixed, pathogenic and benign variants get
statistically indistinguishable attribution behavior. What the corrected
attribution *does* reliably show is strong **local** sensitivity — it
consistently attributes highly near wherever the sequence was actually
perturbed (median rank 19/393) — which is a real, biologically sane property
for a variant-effect probe to have. There's no evidence here that the model
additionally "understands" the DBD as a structural unit beyond that local
effect (e.g., no sign of allosteric attribution to the DBD for mutations
located elsewhere).

As an example, the corrected attribution profile for a real hotspot variant
(R282P, one of the six well-established TP53 mutation hotspots) shows a clear
local peak right at the mutated position, inside the DBD:

![Attribution profile example](figures/attribution_profile_example.png)

---

## Follow-up — Testing a stricter target (zinc-binding site), and finding a second artifact

The DBD is ~half the protein, which makes "attribution lands somewhere in the
DBD" a fairly easy bar. A much stricter, more falsifiable test: TP53 coordinates
a single structural zinc ion through exactly 4 residues (Cys176, His179,
Cys238, Cys242 — Cho et al. 1994, PDB 1TUP). Random chance of any of these 4
exact positions appearing in a random top-10 (out of 393) is only ~9.8%.

Initial result looked strong — **54.9%** of variants had a zinc-binding residue
in their corrected top-10. But breaking it down by individual residue
([`src/validate_zinc_site.py`](src/validate_zinc_site.py)) showed the effect
was almost entirely carried by one position: His179 alone appeared in the
top-10 for **42.1%** of variants, vs. 6.5%/11.2%/12.2% for the other three.
That kind of single-position dominance was exactly the pattern that flagged
position 297 as an artifact in Key Finding #1, so it got the same scrutiny
([`src/investigate_position_179.py`](src/investigate_position_179.py)):

- Hidden-state norm at position 179 is unremarkable (1.00x the sequence
  median) on the wild-type sequence, a real distant mutant, and a random
  control — same as 297, no "massive activation."
- Unlike 297, position 179 does get mutated in this dataset (4/385 variants,
  all pathogenic — consistent with disrupting the zinc site being severely
  damaging). But attribution at 179 doesn't decay with distance from the
  actual mutation the way a genuine local structural effect should
  (correlation with distance: **+0.168**, i.e. essentially flat-to-slightly
  positive — variants mutated 100-400 residues away show *higher* attribution
  at 179 than variants mutated within 5 residues of it).

**Conclusion:** this looks like a second, milder instance of the same
IG-baseline-path artifact from Key Finding #1, not evidence that the model
understands the zinc-binding site. Reported honestly rather than sold as a
finding — residues 176, 238, and 242 individually show a modest, real
enrichment (2.5x-5x over chance), but 179 is excluded from any claim pending
further investigation.

---

## Key Finding #3 — It's the baseline (N=1 vs. many), not Captum or IG

Key Finding #1 fixed the position-297 artifact by baseline-correcting Captum's
raw output after the fact. That raises a sharper question: was the artifact
really about *Captum*, or just about using a single fixed baseline — i.e. a
sample size of one — to define "no information about this residue"?

**Why not just use Captum's own `GradientShap`?** It would have been the easy
answer — Captum ships an implementation of Expected Gradients under that
name. But `GradientShap` *is* SHAP's algorithm (Erion et al. 2019), just
inside the Captum package — using it wouldn't test anything genuinely
different from Captum's `IntegratedGradients`, it'd just be relabeling the
same comparison. Instead, three genuinely distinct configurations were run
and compared head-to-head, reporting both the per-variant exact-match rate
and residue-level coverage (of all the distinct residues actually mutated in
each method's tested set, how many did it correctly flag as top-1 for at
least one variant — [`src/compare_methods_coverage.py`](src/compare_methods_coverage.py)):

| Method | Baseline | Variants tested | Exact match (per variant) | Distinct residues recovered |
|---|---|---|---|---|
| Captum `IntegratedGradients` ([`attribution.py`](src/attribution.py)) | 1 fixed (`<mask>` everywhere) | 385 | 37.9% | 107/209 (51.2%) |
| `shap.GradientExplainer` ([`validate_shap.py`](src/validate_shap.py)) — Expected Gradients | 20 real sequences, averaged | 60 | 86.7% | 45/52 (86.5%) |
| Captum `IntegratedGradients`, multi-baseline ([`attribution_multi_baseline.py`](src/attribution_multi_baseline.py)) | 10 real sequences, averaged, using nothing but Captum's own IG primitive | 60 | 80.0% | 43/54 (79.6%) |

**Confirmed:** using Captum's own `IntegratedGradients`, with no SHAP
involved, but averaging over 10 real baselines instead of 1 fixed one, closes
almost all of the gap to SHAP's Expected Gradients (80.0% vs. 86.7% exact
match; 79.6% vs. 86.5% residue coverage) — both dramatically better than the
single-baseline version (37.9% / 51.2%), and neither shows any trace of a
position-297-style artifact (top-1 position was unique across 45-48 of the
60 tested variants in both). SHAP still comes out ~6-7 points ahead in both
metrics — plausibly just from using twice as many background samples (20 vs.
10; not tested at matched N), or from some other detail of Expected
Gradients' sampling scheme — so this isn't "the two are literally
interchangeable." What it does confirm: **the overwhelming majority of the
gap between the original single-baseline result and either fix is explained
by baseline *count*, not by IG vs. SHAP or Captum vs. any other library** —
same conclusion, just not overclaiming exact equivalence. The same
core fix is
available without ever leaving Captum, just by choosing a better baseline
strategy.

This mirrors a lesson from my own earlier work on evaluation bias in
computational biology (Norel R, Rice JJ, Stolovitzky G, 2011, ["The
self-assessment trap: can we all be better than
average?"](https://doi.org/10.1038/msb.2011.70), *Molecular Systems Biology*
7:537): judging something against a single reference point — one baseline,
one metric, one held-out judge — is a sample of size one, with all the
idiosyncratic noise that implies. Aggregating over several independent
references, rather than trusting any single one, is exactly what let a
DREAM2 challenge's aggregate prediction beat every individual team (Figure 1
below) — the same statistical principle, applied here to attribution
baselines instead of challenge submissions.

![Figure 1 from Norel, Rice & Stolovitzky (2011), Mol Syst Biol 7:537](figures/self_assessment_trap_fig1.png)

---

## Status

✅ Data pipeline, ESM2 embeddings, linear probe, Captum attribution, domain
validation, analysis notebook (`notebooks/analysis.ipynb`), zinc-binding-site
follow-up, Streamlit explorer, and the SHAP/multi-baseline cross-validation
(Key Finding #3) all complete.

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
python src/data_prep.py            # ClinVar + UniProt -> data/processed/tp53_variants.csv
python src/embeddings.py           # ESM2 embeddings -> data/processed/tp53_embeddings.npz
python src/probe.py                # linear probe -> models/linear_probe.joblib
python src/attribution.py          # Captum IG, single <mask> baseline -> tp53_attributions.npz
python src/diagnose_artifact.py    # (optional) investigates the position-297 artifact, Key Finding #1
python src/validate_domain.py      # attribution vs. DNA-binding domain, Key Finding #2
python src/validate_zinc_site.py   # stricter zinc-binding-site test, follow-up
python src/investigate_position_179.py  # (optional) investigates a second artifact candidate
python src/validate_shap.py        # SHAP GradientExplainer cross-validation, Key Finding #3
python src/attribution_multi_baseline.py  # Captum IG, multi-baseline, Key Finding #3
python src/compare_methods_coverage.py    # final 3-way method comparison table
streamlit run app.py               # interactive explorer
```

---

## Stack

- **ESM2** (`facebook/esm2_t12_35M_UR50D`) — frozen protein language model
- **Captum** — Integrated Gradients attribution (single and multi-baseline)
- **SHAP** — GradientExplainer (Expected Gradients), cross-validation
- **scikit-learn** — linear probe (logistic regression)
- **HuggingFace Transformers, PyTorch** — model loading and inference
- **Streamlit, Plotly** — interactive variant explorer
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
│   ├── data_prep.py                    # ClinVar + UniProt -> labeled variant dataset
│   ├── embeddings.py                   # ESM2 embeddings (frozen)
│   ├── probe.py                        # linear probe, cross-validated
│   ├── attribution.py                  # Captum IG, single <mask> baseline
│   ├── diagnose_artifact.py            # investigates the position-297 artifact
│   ├── validate_domain.py              # attribution vs. known DNA-binding domain
│   ├── validate_zinc_site.py           # stricter zinc-binding-site test
│   ├── investigate_position_179.py     # investigates a second artifact candidate
│   ├── validate_shap.py                # SHAP GradientExplainer cross-validation
│   ├── attribution_multi_baseline.py   # Captum IG, multi-baseline (no SHAP)
│   └── compare_methods_coverage.py     # final 3-way method comparison
├── notebooks/
├── figures/
├── app.py                 # Streamlit explorer
├── requirements.txt
└── README.md
```

---

**Author:** Raquel (Kely) Norel, PhD — [LinkedIn](https://www.linkedin.com/in/raquel-norel) · [Google Scholar](https://scholar.google.com/citations?user=_7vMqI4AAAAJ&hl=en)
