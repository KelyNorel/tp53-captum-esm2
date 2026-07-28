"""
compare_methods_coverage.py — Residue-level comparison of the three
attribution configurations (Key Finding #3): for each method's own tested
subset, how many DISTINCT mutated residue positions does it correctly
identify as top-1 (exact match), out of how many distinct positions were
actually tested?

This is a coverage view rather than a per-variant view: if a position is
hit by more than one variant (e.g. R175 has multiple different
substitutions in this dataset), it's counted once, and "recovered" if at
least one of its variants got an exact top-1 match. Complements the
per-variant exact-match rate already computed for each method.

Run locally (no model runs needed, just the three CSVs already produced):
    python src/compare_methods_coverage.py
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def summarize(name, df, position_col, pred_col):
    df = df.copy()
    df["match"] = df[position_col] == df[pred_col]

    n_variants = len(df)
    n_unique_positions = df[position_col].nunique()

    exact_match_rate = df["match"].mean()

    recovered_positions = df.loc[df["match"], position_col].nunique()
    coverage_rate = recovered_positions / n_unique_positions

    print(f"--- {name} ---")
    print(f"  variants tested:              {n_variants}")
    print(f"  distinct mutated positions:   {n_unique_positions}")
    print(f"  exact match rate (variants):  {exact_match_rate:.1%}")
    print(f"  distinct positions recovered: {recovered_positions} / {n_unique_positions} "
          f"({coverage_rate:.1%})")
    print()
    return {
        "method": name,
        "n_variants": n_variants,
        "n_unique_positions": n_unique_positions,
        "exact_match_rate": exact_match_rate,
        "recovered_positions": recovered_positions,
        "coverage_rate": coverage_rate,
    }


def main():
    captum_single = pd.read_csv(DATA_DIR / "attribution_validation.csv")
    shap_df = pd.read_csv(DATA_DIR / "shap_validation_summary.csv")
    multi_baseline_df = pd.read_csv(DATA_DIR / "multi_baseline_validation_summary.csv")

    results = [
        summarize("Captum IG, single <mask> baseline (all 385)",
                   captum_single, "mut_position", "top1_corrected_position"),
        summarize("SHAP GradientExplainer, n=60 subsample",
                   shap_df, "position", "shap_top1_position"),
        summarize("Captum IG, multi-baseline (N=10), n=60 subsample",
                   multi_baseline_df, "position", "multi_baseline_top1_position"),
    ]

    out = pd.DataFrame(results)
    out_path = DATA_DIR / "method_coverage_comparison.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
