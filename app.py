"""
app.py — Streamlit explorer for the TP53 + ESM2 + Captum project.

Lets you pick any of the 385 ClinVar variants, see the linear probe's
prediction, and inspect the (baseline-corrected) Captum attribution profile
against TP53's DNA-binding domain and known hotspots.

Run:
    streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
MODELS = Path(__file__).parent / "models"

PATHOGENIC_COLOR = "#c0392b"
BENIGN_COLOR = "#2c7a4b"
DBD_COLOR = "rgba(120,120,120,0.18)"
ACCENT = "#2980b9"

st.set_page_config(page_title="TP53 x ESM2 x Captum", page_icon="\U0001F9EC", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    .badge {
        display: inline-block; padding: 4px 14px; border-radius: 999px;
        font-weight: 600; font-size: 0.95rem; color: white;
    }
    .badge-path {background-color: #c0392b;}
    .badge-benign {background-color: #2c7a4b;}
    .badge-neutral {background-color: #7f8c8d;}
    .metric-card {
        background: #f7f8fa; border-radius: 10px; padding: 14px 18px;
        border: 1px solid #e6e8eb; text-align: center;
    }
    .metric-label {font-size: 0.78rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.03em;}
    .metric-value {font-size: 1.35rem; font-weight: 700; margin-top: 2px;}
    .hero {
        background: linear-gradient(135deg, #1b2a41 0%, #2c5364 100%);
        padding: 26px 30px; border-radius: 14px; color: white; margin-bottom: 1.2rem;
    }
    .hero h1 {margin: 0; font-size: 1.7rem;}
    .hero p {margin: 6px 0 0 0; opacity: 0.85; font-size: 0.95rem;}
    .note-box {
        background: #fff8e6; border-left: 4px solid #e0a800; border-radius: 6px;
        padding: 12px 16px; font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🧬 TP53 Pathogenicity — Frozen ESM2 + Linear Probe + Captum</h1>
      <p>Predicts pathogenic vs. benign for TP53 missense variants (ClinVar labels) from a linear
      probe on frozen ESM2 embeddings, then explains each prediction with Captum Integrated
      Gradients — validated against the known DNA-binding domain (UniProt P04637).</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading dataset, embeddings, and attribution results...")
def load_data():
    variants = pd.read_csv(DATA / "processed" / "tp53_variants.csv")
    validation = pd.read_csv(DATA / "processed" / "attribution_validation.csv")
    with np.load(DATA / "processed" / "tp53_attributions.npz") as attr_data:
        position_attribution = np.array(attr_data["position_attribution"])
        attr_variation_ids_ = np.array(attr_data["variation_id"])
    with np.load(DATA / "processed" / "tp53_embeddings.npz") as raw_emb:
        emb_data_ = {k: np.array(v) for k, v in raw_emb.items()}  # plain dict, picklable
    domains_ = json.loads((DATA / "raw" / "uniprot_domains.json").read_text())
    domain_summary_ = json.loads((DATA / "processed" / "domain_validation_summary.json").read_text())

    zinc_summary_ = None
    zinc_path = DATA / "processed" / "zinc_site_validation.csv"
    if zinc_path.exists():
        zinc_summary_ = pd.read_csv(zinc_path)

    merged_ = variants.merge(validation, on=["variation_id", "label"], suffixes=("", "_val"))

    abs_attr = np.abs(position_attribution)
    corrected_ = abs_attr - abs_attr.mean(axis=0, keepdims=True)

    return merged_, corrected_, attr_variation_ids_, emb_data_, domains_, domain_summary_, zinc_summary_


@st.cache_resource(show_spinner="Loading trained probe...")
def load_probe():
    return joblib.load(MODELS / "linear_probe.joblib")


with st.spinner("Starting up — loading data, this should only take a few seconds..."):
    merged, corrected, attr_variation_ids, emb_data, domains, domain_summary, zinc_summary = load_data()
    probe = load_probe()

dbd_start, dbd_end = next(
    (f["start"], f["end"]) for f in domains["features"] if f["type"] == "DNA binding domain"
)
hotspots = domains["known_hotspots"]
seq_len = domains["length"]


def metric_card(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


tab_explorer, tab_summary = st.tabs(["🔎 Variant Explorer", "📊 Project Summary"])

# ---------------------------------------------------------------- Explorer
with tab_explorer:
    col_filter, col_main = st.columns([1, 3], gap="large")

    with col_filter:
        st.subheader("Filter")
        label_filter = st.radio("Classification", ["All", "Pathogenic", "Benign"], index=0)
        location_filter = st.radio("Mutation location", ["All", "Inside DBD", "Outside DBD"], index=0)

        filtered = merged.copy()
        if label_filter == "Pathogenic":
            filtered = filtered[filtered["label"] == 1]
        elif label_filter == "Benign":
            filtered = filtered[filtered["label"] == 0]
        if location_filter == "Inside DBD":
            filtered = filtered[filtered["mut_in_dbd"]]
        elif location_filter == "Outside DBD":
            filtered = filtered[~filtered["mut_in_dbd"]]

        options = filtered.apply(
            lambda r: f"{r['wt_aa']}{r['position']}{r['mut_aa']}  ({'Pathogenic' if r['label'] == 1 else 'Benign'})",
            axis=1,
        )
        if len(options) == 0:
            st.warning("No variants match this filter.")
            st.stop()
        choice = st.selectbox(f"Variant ({len(options)} matching)", options)
        selected_row = filtered.iloc[options.tolist().index(choice)]

        st.caption("🔴 red dashed line = mutated position\n\n⬜ gray band = DNA-binding domain\n\n⚫ thin lines = known hotspots")

    with col_main:
        badge_class = "badge-path" if selected_row["label"] == 1 else "badge-benign"
        badge_text = "PATHOGENIC" if selected_row["label"] == 1 else "BENIGN"
        st.markdown(
            f"### {selected_row['hgvs']} &nbsp; <span class='badge {badge_class}'>{badge_text}</span>",
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric_card("Mutated position", int(selected_row["position"]))
        with m2:
            metric_card("In DNA-binding domain", "Yes" if selected_row["mut_in_dbd"] else "No")
        with m3:
            metric_card("Known hotspot", "Yes" if selected_row["mut_is_hotspot"] else "No")
        with m4:
            metric_card("Review status", selected_row["review_status"].split(",")[0].title())

        st.write("")

        with st.spinner("Scoring variant with the linear probe..."):
            row_idx = np.where(attr_variation_ids == selected_row["variation_id"])[0][0]
            best_feat = "mut_embeddings"  # matches probe.py's winning feature set
            x = emb_data[best_feat][row_idx : row_idx + 1]
            proba = probe.predict_proba(x)[0, 1]

        pred_label = "Pathogenic" if proba >= 0.5 else "Benign"
        actual_label = "Pathogenic" if selected_row["label"] == 1 else "Benign"
        is_correct = pred_label == actual_label

        pred_col, rank_col = st.columns(2)
        with pred_col:
            st.markdown(f"**Probe prediction:** {'✅' if is_correct else '❌'} **{pred_label}**")
            st.progress(float(proba), text=f"P(pathogenic) = {proba:.2f}")
        with rank_col:
            rank = int(selected_row["corrected_rank_of_mut_pos"])
            pct = 100 * (1 - rank / seq_len)
            st.markdown(f"**Mutated-position attribution rank:** #{rank} of {seq_len} (top {100-pct:.0f}%)")
            top1_pos = int(selected_row["top1_corrected_position"])
            st.markdown(
                f"**Top-1 attributed residue:** {top1_pos} "
                f"({'🟩 inside' if selected_row['top1_in_dbd'] else '⬜ outside'} the DBD)"
            )

        st.write("")

        profile = corrected[row_idx]
        x_axis = np.arange(1, seq_len + 1)

        fig = go.Figure()
        fig.add_vrect(
            x0=dbd_start, x1=dbd_end, fillcolor=DBD_COLOR, line_width=0,
            annotation_text="DNA-binding domain", annotation_position="top left",
        )
        for h in hotspots:
            fig.add_vline(x=h, line_width=1, line_color="#333", opacity=0.35)
        fig.add_trace(
            go.Scatter(
                x=x_axis, y=profile, mode="lines", line=dict(color=ACCENT, width=1.6),
                name="Corrected attribution",
                hovertemplate="position %{x}<br>attribution %{y:.3f}<extra></extra>",
            )
        )
        fig.add_vline(
            x=int(selected_row["position"]), line_width=2, line_dash="dash",
            line_color=PATHOGENIC_COLOR,
        )
        fig.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=40, b=10),
            xaxis_title="TP53 residue position",
            yaxis_title="Corrected attribution",
            showlegend=False,
            plot_bgcolor="white",
            hovermode="x unified",
        )
        fig.update_xaxes(showgrid=True, gridcolor="#eee")
        fig.update_yaxes(showgrid=True, gridcolor="#eee", zeroline=True, zerolinecolor="#ccc")
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Thin gray vertical lines mark the six well-established TP53 mutation hotspots "
            "(R175, R245, R248, R249, R273, R282). Attribution is baseline-corrected — see "
            "README 'Key Finding #1' for why the raw version isn't usable directly."
        )

# ---------------------------------------------------------------- Summary
with tab_summary:
    st.subheader("Dataset")
    n_path = int((merged["label"] == 1).sum())
    n_benign = int((merged["label"] == 0).sum())
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Total variants", len(merged))
    with c2:
        metric_card("Pathogenic", n_path)
    with c3:
        metric_card("Benign", n_benign)

    st.write("")
    st.subheader("Linear probe (5-fold CV)")
    try:
        probe_results = json.loads((MODELS / "probe_results.json").read_text())
        best = probe_results["best_feature_set"]
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Accuracy", f"{probe_results['results'][best]['accuracy']:.3f}")
        with c2:
            metric_card("ROC-AUC", f"{probe_results['results'][best]['auc']:.3f}")
        with c3:
            metric_card("Baseline (majority class)", f"{probe_results['baseline_accuracy']:.3f}")
    except FileNotFoundError:
        st.info("Run `python src/probe.py` to populate this section.")

    st.write("")
    st.subheader("Domain validation (corrected attribution)")
    dcol1, dcol2, dcol3 = st.columns(3)
    with dcol1:
        metric_card("Top-1 in DBD (overall)", f"{domain_summary['top1_corrected_position_in_dbd_rate']:.1%}")
    with dcol2:
        metric_card("Expected by chance", f"{domain_summary['expected_rate_if_random']:.1%}")
    with dcol3:
        metric_card("Median rank of mutated position", f"{domain_summary['median_rank_of_mutated_position']:.0f} / {seq_len}")

    st.markdown(
        """
        <div class="note-box">
        <b>Honest read:</b> this domain-level enrichment is almost entirely inherited from where
        mutations happen to fall in this dataset (pathogenic variants are overwhelmingly located
        inside the DBD already — real TP53 biology), not independent evidence the model
        "understands" the DBD as a structural unit. What holds up is strong <i>local</i>
        sensitivity to the actual mutated position. See README "Key Finding #2" for the full,
        confound-controlled breakdown.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Full domain validation summary (JSON)"):
        st.json(domain_summary, expanded=False)

    if zinc_summary is not None:
        st.write("")
        st.subheader("Follow-up: zinc-binding site (stricter target)")
        zinc_rate = zinc_summary["zinc_site_in_top10"].mean()
        st.markdown(
            f"""
            <div class="note-box">
            Tested a stricter, more specific target than the whole DBD: TP53's 4 exact
            zinc-coordinating residues (Cys176, His179, Cys238, Cys242). Aggregate hit rate
            in the corrected top-10: <b>{zinc_rate:.1%}</b> (vs. ~9.8% by chance) — looked
            promising until broken down per-residue: His179 alone accounted for most of it
            (42.1% of variants) and didn't survive the same artifact checks used in Key
            Finding #1 (attribution there doesn't decay with distance to the actual
            mutation). Reported as an inconclusive/likely-artifact follow-up, not a finding
            — see README for the full investigation.
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig_dir = Path(__file__).parent / "figures"
    if (fig_dir / "roc_curve.png").exists():
        st.write("")
        st.subheader("Figures")
        fig_cols = st.columns(2)
        fig_files = [
            "roc_curve.png",
            "artifact_correction.png",
            "attribution_profile_example.png",
            "domain_enrichment_controlled.png",
        ]
        for i, f in enumerate(fig_files):
            path = fig_dir / f
            if path.exists():
                fig_cols[i % 2].image(str(path), use_container_width=True)
