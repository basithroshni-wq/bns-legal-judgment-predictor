import streamlit as st
import os
import sys

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.pipeline import LegalJudgementPredictorPipeline
from src.core.document_reader import DocumentReader
from src.stage1_understanding.llm_client import LLMProvider

st.set_page_config(
    page_title="BNS Legal Judgment Predictor",
    page_icon="⚖️",
    layout="wide"
)

@st.cache_resource
def load_pipeline(use_real_corpus: bool = False):
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    real_path = os.path.join(base_dir, "data", "processed", "real_case_base_train.json")
    extras = [real_path] if (use_real_corpus and os.path.exists(real_path)) else None
    return LegalJudgementPredictorPipeline(extra_cases_paths=extras)

@st.cache_resource(show_spinner="Downloading and loading open-weight model into memory...")
def load_hf_extractor_cached(model_id: str, load_in_4bit: bool):
    return LLMProvider.load_huggingface_safe(model_id=model_id, load_in_4bit=load_in_4bit)

_REAL_CORPUS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "processed", "real_case_base_train.json",
)
st.sidebar.title("⚖️ BNS Legal Predictor")
st.sidebar.markdown("**M.Tech Project | Indian Criminal Law**")
st.sidebar.caption("🔒 100% Local & Open-Weight (No External Cloud APIs)")
st.sidebar.markdown("---")

corpus_options = ["50 Curated Seeds (Fast Demo)"]
if os.path.exists(_REAL_CORPUS_PATH):
    corpus_options.append("Real SC Judgments + 50 Seeds")
corpus_choice = st.sidebar.selectbox("Precedent Case-Base:", corpus_options)
pipeline = load_pipeline(use_real_corpus=(corpus_choice == "Real SC Judgments + 50 Seeds"))

# Sample FIR Templates for quick testing
SAMPLE_FIRS = {
    "Premeditated Axe Murder (IPC 302 / BNS 103)": (
        "Accused armed with a sharp iron axe concealed behind clothes waited in ambush for the victim near the agricultural field. "
        "Upon the victim's arrival, the accused struck repeated fatal blows to the head and neck, causing immediate death due to craniocerebral damage."
    ),
    "Sudden Quarrel Culpable Homicide (IPC 304 / BNS 105)": (
        "A sudden heated quarrel erupted between adjacent farm owners over an irrigation water channel. In the heat of passion without premeditation, "
        "the accused picked up a wooden lathi lying nearby and struck a single blow to the victim's head, who succumbed to intracranial haemorrhage."
    ),
    "Attempt to Murder with Firearm (IPC 307 / BNS 109)": (
        "Accused fired multiple rounds from an unlicensed country-made pistol at the victim following a commercial feud. "
        "Bullet grazed the chest and punctured upper shoulder; emergency surgical intervention saved the victim's life."
    ),
    "Armed Dacoity with Murder (IPC 396 / BNS 310(3))": (
        "Five armed accused forcefully entered the residence of a merchant at midnight wielding pistols and iron rods. "
        "They looted gold ornaments, cash, and shot the night watchman dead upon resisting."
    ),
    "Fatal Rash Driving (IPC 304A / BNS 106(1))": (
        "Accused driving a heavy SUV at excessive speed under intoxication jumped the red signal on Outer Ring Road, "
        "ramming into a stationary motorcycle and killing the rider instantaneously on impact."
    )
}

# Sidebar already initialized above (Precedent Case-Base selector)

# LLM Engine Selector (Strictly Local & Open-Weight)
st.sidebar.subheader("Stage 1 Extractor Engine")
llm_mode = st.sidebar.selectbox(
    "Choose Fact Extractor Backend:",
    [
        "Offline Rule-Grounded Engine (Instant, Default)",
        "Open-Weight LLM (HuggingFace / Kaggle GPU)",
        "Local Air-Gapped Ollama (localhost:11434)",
    ]
)

if llm_mode == "Open-Weight LLM (HuggingFace / Kaggle GPU)":
    hf_choice = st.sidebar.selectbox(
        "Select Open-Weight Model:",
        [
            "Qwen/Qwen2.5-1.5B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
            "Custom HuggingFace Model ID",
        ]
    )
    if hf_choice == "Custom HuggingFace Model ID":
        hf_model_id = st.sidebar.text_input("Model ID:", "Qwen/Qwen2.5-1.5B-Instruct")
    else:
        hf_model_id = hf_choice

    use_4bit = st.sidebar.checkbox("Use 4-bit Quantization on GPU (Recommended for 3B/7B)", value=True)
    load_model_btn = st.sidebar.button("Load Open-Weight Model", use_container_width=True)

    if "hf_loaded_id" not in st.session_state:
        st.session_state["hf_loaded_id"] = None
        st.session_state["hf_status"] = None

    if load_model_btn or st.session_state["hf_loaded_id"] == (hf_model_id, use_4bit):
        extractor_fn, status = load_hf_extractor_cached(hf_model_id, use_4bit)
        st.session_state["hf_loaded_id"] = (hf_model_id, use_4bit)
        st.session_state["hf_status"] = status
        if extractor_fn is not None:
            pipeline.extractor.llm_callable = extractor_fn
            q_label = "4-bit" if status.get("quantized_4bit") else "FP16/FP32"
            st.sidebar.success(
                f"✅ Active: {hf_model_id} on {status['device'].upper()} ({q_label})"
            )
        else:
            pipeline.extractor.llm_callable = None
            st.sidebar.warning(
                f"⚠️ Model could not load ({status.get('error')}). Using Offline Rule-Grounded fallback."
            )
    else:
        pipeline.extractor.llm_callable = None
        st.sidebar.info("Click 'Load Open-Weight Model' above to initialize weights in memory.")

elif llm_mode == "Local Air-Gapped Ollama (localhost:11434)":
    ollama_model = st.sidebar.text_input("Ollama Model Name:", "llama3:8b")
    ollama_host = st.sidebar.text_input("Ollama URL:", "http://localhost:11434")
    pipeline.extractor.llm_callable = LLMProvider.get_ollama_client(model=ollama_model, host=ollama_host)
    st.sidebar.info(f"Configured for local Ollama ({ollama_model}). Falls back automatically if server is offline.")
else:
    pipeline.extractor.llm_callable = None
    st.sidebar.caption("Using offline deterministic legal engine (CPU, 0 ms latency).")

st.sidebar.markdown("---")
st.sidebar.subheader("System Metadata")
neural_status = (
    f"ACTIVE (`thr={pipeline.neural_head.threshold:.2f}`, `T={pipeline.neural_head.temperature:.2f}`, "
    f"`{len(pipeline.neural_head.label_map_ipc)}` IPC decoded)"
    if pipeline.neural_head.available
    else "Inactive *(drop Drive weights into `models/inlegalbert_charges/`)*"
)
bns_zs_status = f"{len(pipeline.bns_zero_shot.entries)} provisions (`{pipeline.bns_zero_shot.source}`)"
conf_status = (
    f"Calibrated (`q_hat={pipeline.conformal.q_hat:.3f}`, {int(pipeline.conformal.target_coverage*100)}%)"
    if pipeline.conformal.is_calibrated
    else "Default prior"
)
st.sidebar.info(
    f"📘 **Statute Nodes:** {len(pipeline.aligner.by_ipc)} IPC & BNS sections\n\n"
    f"🏛️ **Case-Base:** {len(pipeline.case_base.raw_cases)} Masked Precedents "
    f"({', '.join(f'{v} {k}' for k, v in pipeline.case_base.source_counts.items())})\n\n"
    f"🧠 **InLegalBERT:** {neural_status}\n\n"
    f"🆕 **BNS Zero-Shot:** {bns_zs_status}\n\n"
    f"📏 **Conformal:** {conf_status}\n\n"
    f"🔍 **Retrieval:** PPR + WL Kernel + Optimal Transport + BM25 *(No Cosine)*\n\n"
    f"🛡️ **Statute Compliance:** 100% Guaranteed"
)

st.sidebar.subheader("IPC $\\to$ BNS Quick Lookup")
search_sec = st.sidebar.text_input("Enter IPC Section (e.g. 302, 304, 379)", "302")
if search_sec:
    sec_info = pipeline.aligner.get_by_ipc(search_sec)
    if sec_info:
        st.sidebar.success(
            f"**IPC {sec_info.ipc} $\\leftrightarrow$ BNS {sec_info.bns}**\n\n"
            f"**Title:** {sec_info.title}\n\n"
            f"**Range:** {sec_info.min_years} to {sec_info.max_years} years\n\n"
            f"**Bail:** {'Bailable' if sec_info.bailable else 'Non-Bailable'}\n\n"
            f"**Court:** {sec_info.court_tier} Court"
        )
    else:
        st.sidebar.warning("Section not found in core 50 mapping.")

# Main Page Header
st.title("A BNS-Aware, Statute-Constrained Legal Judgment Predictor")
st.markdown(
    "A decision-support system for Indian criminal cases that ingests pre-verdict FIRs, "
    "constructs typed case graphs, executes non-cosine topological precedent retrieval, and "
    "enforces neuro-symbolic statute bounds under the **Bharatiya Nyaya Sanhita (2024)**."
)

col_input, col_meta = st.columns([2, 1])

with col_input:
    st.subheader("1. Input Case FIR / Chargesheet")

    uploaded_file = st.file_uploader("📂 Upload FIR / Judgment Document (PDF, DOCX, or TXT):", type=["pdf", "docx", "txt"])
    preset_choice = st.selectbox("Or Select a Sample Pre-Loaded Scenario:", ["Custom Input"] + list(SAMPLE_FIRS.keys()))

    fir_text = ""
    if uploaded_file is not None:
        try:
            fir_text = DocumentReader.extract_text(uploaded_file.read(), filename=uploaded_file.name)
            st.success(f"Successfully extracted {len(fir_text.split())} words from '{uploaded_file.name}'")
        except Exception as exc:
            st.error(f"Could not read uploaded file: {exc}")
            fir_text = ""

        fir_text = st.text_area("Extracted FIR Text (editable):", value=fir_text, height=160)
    elif preset_choice == "Custom Input":
        fir_text = st.text_area(
            "Enter Raw FIR / Chargesheet Narrative:",
            height=160,
            placeholder="Type, paste, or upload pre-verdict FIR facts here..."
        )
    else:
        fir_text = st.text_area(
            "Enter Raw FIR / Chargesheet Narrative:",
            value=SAMPLE_FIRS[preset_choice],
            height=160
        )

with col_meta:
    st.subheader("Temporal Guard")
    query_date = st.date_input("Query Case Date:", value=None)
    date_str = str(query_date) if query_date else "2024-08-01"
    st.caption("Temporal Guard ensures precedents decided AFTER this date are blocked to prevent data leakage.")

    run_btn = st.button("🚀 Run Full Prognosis Pipeline", type="primary", use_container_width=True)

if run_btn:
    if not fir_text.strip():
        st.error("Please enter or upload a valid FIR narrative to analyze.")
    else:
        with st.spinner("Analyzing FIR, building case graphs, and computing non-cosine topological similarities..."):
            report = pipeline.predict(fir_text=fir_text, query_date=date_str)

        st.markdown("---")
        st.subheader("2. Executive Case Brief & Prognosis Report")

        if pipeline.extractor.last_error:
            st.warning(f"ℹ️ {pipeline.extractor.last_error}")

        # Summary Box
        st.markdown(
            f"""
            <div style="background-color: #f0f2f6; padding: 15px; border-radius: 8px; border-left: 5px solid #1f77b4; color: #222;">
                <h4 style="margin-top:0; color: #111;">📋 Synthesized Case Brief</h4>
                <p style="color: #333;">{report.case_summary}</p>
                <h4 style="margin-top:10px; color: #111;">⚖️ Judicial Rationale</h4>
                <p style="color: #333;">{report.judicial_rationale}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # Metric Badges
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Primary BNS Charge", ", ".join(report.bns_charges[:2]))
            st.caption(f"IPC Equivalents: {', '.join(report.ipc_charges[:2])}")
        with c2:
            st.metric("Imprisonment Bucket", report.imprisonment_bucket.upper())
            if report.sentence_prediction_set:
                cov = int((report.conformal_coverage_target or 0.90) * 100)
                st.caption(f"{cov}% Conformal Set: {', '.join(b.upper() for b in report.sentence_prediction_set)}")
            else:
                st.caption(report.imprisonment_years_range)
        with c3:
            st.metric("Fine Range", report.fine_bucket.replace('_', ' ').title())
            st.caption(f"Court: {report.court_tier} | {'Bailable' if report.bailable else 'Non-Bailable'}")
        with c4:
            st.metric("Confidence Score", f"{int(report.confidence_score * 100)}%")
            if report.abstain:
                st.error("⚠️ ABSTAIN (Needs Review)")
            else:
                st.success("✅ High Consensus")

        st.markdown("---")

        if report.verdict_text_stripped:
            st.info("🛡️ Verdict/sentencing paragraphs were automatically stripped before prediction to prevent outcome leakage.")

        tab_sum, tab1, tab2, tab3 = st.tabs([
            "📋 Executive Summary",
            "🎯 Nearest-Miss Counterfactual",
            "🕸️ Graph Precedents (No Cosine)",
            "📝 Extracted Ingredients",
        ])

        with tab_sum:
            st.subheader(f"Grounded Legal Summary (`{report.summary_mode}`)")
            if report.summary_audit_logs:
                for log in report.summary_audit_logs:
                    st.warning(log)
            if report.key_sentences:
                st.write("**Verbatim Key Sentences from Document:**")
                for s in report.key_sentences:
                    st.markdown(f"> {s}")
            if report.neural_charge_predictions:
                st.markdown("---")
                st.write("**Fine-Tuned `InLegalBERT` Neural Charge Head (Decoded IPC → BNS):**")
                nc_rows = [
                    {
                        "IPC": f"IPC {m['ipc']}",
                        "BNS Equiv.": f"BNS {m['bns']}" if m.get("bns") else "—",
                        "Title": m.get("title") or "—",
                        "Prob.": f"{m['probability']*100:.1f}%",
                        "Fused into Report": "Yes" if m.get("fused") else "Below thr / unmapped",
                    }
                    for m in report.neural_charge_predictions
                ]
                st.table(nc_rows)
            if report.zero_shot_bns_matches:
                st.markdown("---")
                src_tag = report.zero_shot_bns_matches[0].get("source", "bns_catalog")
                st.write(f"**Zero-Shot BNS Definition Matches (`{src_tag}`, BM25):**")
                zs_rows = [
                    {
                        "BNS Section": f"BNS {m['bns_section']}",
                        "Title": m["title"],
                        "IPC Equiv.": m.get("ipc_equivalent") or "—",
                        "Score": f"{m['score']:.2f}",
                        "Definition Snippet": m["snippet"],
                    }
                    for m in report.zero_shot_bns_matches
                ]
                st.table(zs_rows)
            if report.markdown_report:
                st.download_button(
                    label="⬇️ Download Executive Brief (Markdown)",
                    data=report.markdown_report,
                    file_name="bns_executive_brief.md",
                    mime="text/markdown",
                )

        with tab1:
            st.subheader("Causal Explanation via Nearest-Miss Precedent")
            if report.nearest_miss:
                nm = report.nearest_miss
                st.info(f"**Nearest Precedent:** {nm.precedent_title} (Graph Similarity: {int(nm.similarity_score * 100)}%)")
                st.markdown(f"**Legal Rationale of Divergence:** {nm.legal_rationale}")

                st.write("**Fact Diff Analysis (Query Case vs. Nearest-Miss):**")
                diff_rows = []
                for factor, vals in nm.fact_diff.items():
                    diff_rows.append({
                        "Legal Factor": factor.replace('_', ' ').title(),
                        "Current Query Case": str(vals["query_case"]),
                        "Counterfactual Precedent": str(vals["precedent_case"])
                    })
                st.table(diff_rows)
            else:
                st.write("No conflicting nearest-miss was detected within the similarity boundary; precedent consensus is uniform.")

            if report.what_if_counterfactuals:
                st.markdown("---")
                st.subheader("What-If Factor-Flip Counterfactuals")
                st.caption("Single-factor perturbations re-run through the graph + statute masker (0% illegal outcomes).")
                wf_rows = [
                    {
                        "Factor": wf["factor"].replace("_", " ").title(),
                        "Perturbation": wf["change_description"],
                        "Original IPC": ", ".join(wf["original_ipc"]),
                        "New IPC / BNS": f"{', '.join(wf['counterfactual_ipc'])} / {', '.join(wf['counterfactual_bns'])}",
                        "Sentence Shift": f"{wf['original_bucket'].upper()} → {wf['counterfactual_bucket'].upper()}",
                    }
                    for wf in report.what_if_counterfactuals
                ]
                st.table(wf_rows)

        with tab2:
            st.subheader("Top Retrieved Precedents (Fused PPR + WL Kernel + Optimal Transport + BM25)")
            st.caption("Zero cosine similarity used. Precedents ranked by structural graph matching fused with probabilistic BM25 text retrieval.")
            prec_data = []
            for p in report.retrieved_precedents:
                prec_data.append({
                    "Case ID": p["case_id"],
                    "Case Title": p["title"],
                    "Date": p["decision_date"],
                    "Structural Sim": f"{int(p['similarity_score'] * 100)}%",
                    "BNS Sections": ", ".join(p["bns_charges"]),
                    "Sentence": p["sentence_bucket"].upper()
                })
            st.dataframe(prec_data, use_container_width=True)

        with tab3:
            st.subheader("Stage 1 Extracted & Grounded Crime Ingredients")
            st.caption(f"Extractor mode used: `{report.extractor_used}`")
            ing_data = report.extracted_ingredients or {}
            if ing_data.get("offence_tags"):
                st.write("**Detected Offence Signals:** " + ", ".join(f"`{t}`" for t in ing_data["offence_tags"]))
            if ing_data.get("evidence_spans"):
                st.write("**Grounded Evidence Spans (Verbatim from FIR):**")
                st.table([{"Field": k, "Source Quote": v} for k, v in ing_data["evidence_spans"].items()])
            if report.validation_logs:
                for log in report.validation_logs:
                    st.warning(log)
            st.json(ing_data)

        st.caption(f"🛡️ **Disclaimer:** {report.disclaimer}")
