"""
app.py  (Phase 1–5 + Bonus: Guardrails, Conversation Memory, A/B Testing)
--------------------------------------------------------------------------
Streamlit UI featuring:
  Phase 1  — Document upload, ingestion, vector search, citations
  Phase 2  — Query classifier badge + confidence breakdown
  Phase 3  — Named-entity tags on answers
  Phase 4  — Evaluation framework viewer
  Phase 5  — Streaming responses, feedback, analytics dashboard
  Bonus    — Guardrails (prompt injection detection), multi-turn memory,
             A/B testing results viewer

Run:  streamlit run app.py
"""

import os
import time
import streamlit as st
from ingestion import load_and_chunk_directory
from rag_pipeline import RAGPipeline
from feedback_db import (
    log_query, log_feedback,
    get_query_volume, get_label_distribution,
    get_feedback_summary, get_recent_queries,
    get_avg_confidence_by_label,
)
from guardrails import check as guardrail_check, BLOCK_MESSAGE
from memory import ConversationMemory

# ------------------------------------------------------------------ #
# Page config                                                         #
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="Intelligent Document Assistant",
    page_icon="🔬",
    layout="wide",
)

# ------------------------------------------------------------------ #
# CSS                                                                  #
# ------------------------------------------------------------------ #
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.label-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.80em;
    font-weight: 600;
    letter-spacing: 0.03em;
}
.factual    { background:#d1fae5; color:#065f46; }
.summarize  { background:#dbeafe; color:#1e3a8a; }
.analytical { background:#ede9fe; color:#4c1d95; }
.oos        { background:#fee2e2; color:#7f1d1d; }

.entity-tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 10px;
    font-size: 0.76em;
    font-weight: 600;
    margin: 2px 3px;
}
.PER  { background:#fef3c7; color:#92400e; }
.ORG  { background:#d1fae5; color:#065f46; }
.LOC  { background:#dbeafe; color:#1e3a8a; }
.MISC { background:#ede9fe; color:#4c1d95; }

.metric-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ #
# Singleton pipeline                                                  #
# ------------------------------------------------------------------ #
@st.cache_resource(show_spinner="Loading models (embedding + cross-encoder + classifier)…")
def get_pipeline():
    return RAGPipeline(use_reranker=True)

pipeline = get_pipeline()

# ------------------------------------------------------------------ #
# Conversation memory (per session)                                   #
# ------------------------------------------------------------------ #
if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory()
memory: ConversationMemory = st.session_state.memory

# ------------------------------------------------------------------ #
# Label badge helper                                                  #
# ------------------------------------------------------------------ #
LABEL_META = {
    "factual_lookup": ("factual",   "🔍 Factual Lookup"),
    "summarization":  ("summarize", "📝 Summarization"),
    "analytical":     ("analytical","📊 Analytical"),
    "out_of_scope":   ("oos",       "🚫 Out of Scope"),
}

def label_badge(label: str) -> str:
    css, text = LABEL_META.get(label, ("factual", label))
    return f'<span class="label-badge {css}">{text}</span>'

# ------------------------------------------------------------------ #
# Tabs                                                                #
# ------------------------------------------------------------------ #
tab_qa, tab_analytics, tab_eval, tab_p2, tab_p3 = st.tabs([
    "💬 Ask", "📊 Analytics", "🧪 Evaluation", "🤖 Phase 2: Classifier", "🧠 Phase 3: NER Model"
])

# ================================================================== #
# TAB 1 — Q&A                                                        #
# ================================================================== #
with tab_qa:
    col_main, col_sidebar = st.columns([3, 1])

    with col_sidebar:
        st.header("📁 Knowledge Base")
        count = pipeline.store.count()
        st.metric("Chunks stored", count)

        uploaded_files = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="uploader",
        )
        if st.button("⬆ Ingest uploaded files", disabled=not uploaded_files, key="ingest_btn"):
            os.makedirs("uploaded_docs", exist_ok=True)
            for f in uploaded_files:
                with open(os.path.join("uploaded_docs", f.name), "wb") as out:
                    out.write(f.getbuffer())
            with st.spinner("Chunking and embedding…"):
                chunks = load_and_chunk_directory("uploaded_docs")
                pipeline.ingest(chunks)
            st.success(f"✅ Ingested {len(chunks)} chunks!")
            st.rerun()

        if st.button("📂 Load sample_docs", key="load_sample"):
            with st.spinner("Chunking and embedding sample_docs…"):
                chunks = load_and_chunk_directory("sample_docs")
                pipeline.ingest(chunks)
            st.success(f"✅ Ingested {len(chunks)} chunks!")
            st.rerun()

        st.divider()
        top_k   = st.slider("Top-k chunks", 2, 10, 4)
        st.caption("**Phase roadmap**")
        st.markdown("""
- ✅ Phase 1: RAG + FAISS + re-ranking
- ✅ Phase 2: ML query router
- ✅ Phase 3: Fine-tuned NER
- ✅ Phase 4: Evaluation framework
- ✅ Phase 5: Streaming + feedback + analytics
- ✅ Bonus: Guardrails + Memory + A/B + Docker + CI
""")
        st.divider()
        if st.button("🗑 Clear chat history", key="clear_memory"):
            memory.clear()
            st.success("Chat history cleared.")

    with col_main:
        st.title("🔬 Intelligent Document Assistant")
        st.caption("RAG · ML Routing · NER · Streaming · Guardrails · Memory · Analytics")
        st.divider()

        # Show conversation history
        if not memory.is_empty():
            with st.expander(f"💬 Conversation history ({len(memory)} turn(s))", expanded=False):
                for i, turn in enumerate(memory.turns, start=1):
                    st.markdown(f"**Q{i}:** {turn.question}")
                    st.markdown(f"**A{i}:** {turn.answer[:300]}{'...' if len(turn.answer)>300 else ''}")
                    st.divider()

        question = st.text_input(
            "Ask a question about your documents:",
            placeholder="e.g. What is retrieval-augmented generation?",
            key="question_input",
        )

        ask_btn = st.button("🔍 Ask", type="primary", key="ask_btn")

        if ask_btn and question:
            if pipeline.store.count() == 0:
                st.warning("⚠️ No documents ingested yet — use the sidebar to add some.")
            else:
                # --- Guardrail check FIRST ---
                guard = guardrail_check(question)
                if guard.blocked:
                    st.error(f"🛡️ {BLOCK_MESSAGE}")
                    with st.expander("Why was this blocked?"):
                        st.code(guard.reason)
                else:
                    # Augment question with memory context for better retrieval
                    retrieval_question = memory.augment_question(question)
                    t_start = time.time()

                    # --- Pre-classify to show badge before streaming ---
                    classification = pipeline.classifier.classify(question)
                    label      = classification["label"]
                    confidence = classification["confidence"]

                    st.markdown(
                        f"**Query type:** {label_badge(label)}"
                        f"&nbsp;&nbsp;confidence: **{confidence:.1%}**",
                        unsafe_allow_html=True,
                    )
                    with st.expander("Classifier score breakdown", expanded=False):
                        for lbl, score in sorted(
                            classification["all_scores"].items(), key=lambda x: -x[1]
                        ):
                            st.progress(score, text=f"{lbl}: {score:.1%}")

                    st.divider()
                    st.subheader("\U0001f916 Answer")

                    # --- Streaming answer (use memory-augmented question for retrieval) ---
                    result = pipeline.stream_ask(retrieval_question, top_k=top_k)
                    meta   = result["metadata"]

                    answer_text = st.write_stream(result["stream"])

                    # --- Save to conversation memory ---
                    if answer_text and label != "out_of_scope":
                        memory.add(question, answer_text)

                    latency_ms = int((time.time() - t_start) * 1000)

                    # --- Log to DB ---
                    query_id = log_query(
                        question=question,
                        query_label=label,
                        confidence=confidence,
                        answer=answer_text or "",
                        latency_ms=latency_ms,
                    )
                    st.session_state["last_query_id"] = query_id

                    # --- Feedback buttons ---
                    st.divider()
                    fcol1, fcol2, fcol3 = st.columns([1, 1, 8])
                    with fcol1:
                        if st.button("\U0001f44d", key=f"up_{query_id}", help="Good answer"):
                            log_feedback(query_id, "up")
                            st.success("Thanks for the feedback!")
                    with fcol2:
                        if st.button("\U0001f44e", key=f"down_{query_id}", help="Bad answer"):
                            log_feedback(query_id, "down")
                            st.info("Noted — we'll use this to improve.")

                    # --- NER entities (run after streaming finishes) ---
                    if answer_text:
                        from rag_pipeline import _run_ner
                        entities = _run_ner(answer_text)
                        if entities:
                            st.markdown("**Entities detected:**")
                            html = ""
                            for ent in entities:
                                grp = ent["entity"].split("-")[-1]
                                css = grp if grp in ("PER", "ORG", "LOC", "MISC") else "MISC"
                                html += (
                                    f'<span class="entity-tag {css}">'
                                    f'{ent["word"]} '
                                    f'<small>({ent["entity"]} {ent["score"]:.0%})</small>'
                                    f'</span>'
                                )
                            st.markdown(html, unsafe_allow_html=True)

                    # --- Sources ---
                    if meta["sources"]:
                        st.divider()
                        st.subheader("\U0001f4da Sources")
                        for i, s in enumerate(meta["sources"], start=1):
                            rr = f" \u00b7 rerank={s['rerank_score']}" if s.get("rerank_score") else ""
                            with st.expander(
                                f"Source {i}: {s['source']}  (dist={s['distance']}{rr})"
                            ):
                                st.write(s["text"] + "\u2026")

                    st.caption(f"\u23f1 Latency: {latency_ms} ms")


# ================================================================== #
# TAB 2 — Analytics (Phase 5)                                        #
# ================================================================== #
with tab_analytics:
    st.header("📊 Analytics Dashboard")
    st.caption("Live data from the SQLite feedback log")

    if st.button("🔄 Refresh", key="refresh_analytics"):
        st.rerun()

    # --- Top metrics ---
    fb   = get_feedback_summary()
    dist = get_label_distribution()
    rec  = get_recent_queries(limit=5)
    total_queries = sum(r["count"] for r in dist) if dist else 0
    total_up   = fb.get("up", 0)
    total_down = fb.get("down", 0)
    total_fb   = total_up + total_down
    sat_pct    = f"{total_up/total_fb:.0%}" if total_fb > 0 else "N/A"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total queries",     total_queries)
    m2.metric("Thumbs up",         total_up, help="User rated answer helpful")
    m3.metric("Thumbs down",       total_down, help="User rated answer unhelpful")
    m4.metric("Satisfaction rate", sat_pct)

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Query volume (last 7 days)")
        vol = get_query_volume(days=7)
        if vol:
            import pandas as pd
            df_vol = pd.DataFrame(vol).set_index("day")
            st.bar_chart(df_vol["count"])
        else:
            st.info("No queries logged yet.")

    with col_b:
        st.subheader("Query type distribution")
        if dist:
            import pandas as pd
            df_dist = pd.DataFrame(dist).set_index("query_label")
            st.bar_chart(df_dist["count"])
        else:
            st.info("No queries logged yet.")

    st.divider()
    st.subheader("Average classifier confidence per label")
    conf_data = get_avg_confidence_by_label()
    if conf_data:
        import pandas as pd
        df_conf = pd.DataFrame(conf_data)
        st.dataframe(
            df_conf.rename(columns={
                "query_label": "Label",
                "avg_conf":    "Avg Confidence",
                "n":           "Count",
            }),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No data yet.")

    st.divider()
    st.subheader("Recent queries")
    recent = get_recent_queries(limit=20)
    if recent:
        import pandas as pd
        df_rec = pd.DataFrame(recent)
        df_rec["ts"] = pd.to_datetime(df_rec["ts"]).dt.strftime("%H:%M:%S")
        df_rec["confidence"] = df_rec["confidence"].apply(lambda x: f"{x:.0%}")
        df_rec["latency_ms"] = df_rec["latency_ms"].apply(lambda x: f"{x} ms")
        st.dataframe(
            df_rec[["ts", "question", "query_label", "confidence", "latency_ms", "last_vote"]].rename(
                columns={
                    "ts":          "Time",
                    "question":    "Question",
                    "query_label": "Label",
                    "confidence":  "Conf",
                    "latency_ms":  "Latency",
                    "last_vote":   "Feedback",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No recent queries. Ask something in the Q&A tab!")


# ================================================================== #
# TAB 3 — Evaluation (Phase 4)                                       #
# ================================================================== #
with tab_eval:
    st.header("🧪 Evaluation Framework")
    st.markdown("""
**Phase 4** evaluation measures RAG quality without hallucination-prone LLM-judges.
All metrics are computed with sentence-embedding cosine similarity — fast, free, and explainable.

| Metric | What it measures |
|---|---|
| **Faithfulness** | Is the answer grounded in the retrieved chunks? |
| **Answer Relevance** | Does the answer address the question? |
| **Context Precision** | What fraction of retrieved chunks are actually useful? |
| **Context Recall** | Does the context cover the ground truth? |
""")

    st.divider()

    # Show cached results if they exist
    results_path = os.path.join("eval", "eval_results.json")
    if os.path.exists(results_path):
        import json
        import pandas as pd
        with open(results_path) as f:
            results = json.load(f)

        st.subheader("Retrieval strategy comparison")
        rows = []
        for r in results:
            if "error" in r:
                continue
            rows.append({
                "Config":            r["config"],
                "Faithfulness":      r["faithfulness"],
                "Answer Relevance":  r["answer_relevance"],
                "Context Precision": r["context_precision"],
                "Context Recall":    r["context_recall"],
                "Avg Latency (ms)":  r["avg_latency_ms"],
                "N evaluated":       r["n_evaluated"],
            })
        if rows:
            df = pd.DataFrame(rows).set_index("Config")
            st.dataframe(df, use_container_width=True)

            best = df["Faithfulness"].idxmax()
            st.success(f"Best config by Faithfulness: **{best}**")

            # Per-item detail for best config
            best_result = next(r for r in results if r["config"] == best)
            with st.expander("Per-question detail (best config)"):
                df_items = pd.DataFrame(best_result["per_item"])
                st.dataframe(df_items, use_container_width=True)
    else:
        st.info(
            "No eval results yet. Run the evaluation script first:\n\n"
            "```bash\n"
            "# Make sure sample_docs is ingested, then:\n"
            "python -m eval.eval_pipeline\n"
            "```\n\n"
            "This will test 3 retrieval configurations across 25 QA pairs "
            "and save results to `eval/eval_results.json`."
        )

    st.divider()
    st.subheader("Eval set preview (25 QA pairs)")
    eval_path = os.path.join("eval", "eval_set.json")
    if os.path.exists(eval_path):
        import json, pandas as pd
        with open(eval_path) as f:
            eval_set = json.load(f)
        df_eval = pd.DataFrame(eval_set)[["question", "ground_truth"]]
        st.dataframe(df_eval, use_container_width=True, hide_index=True)

# ================================================================== #
# TAB 4 — Phase 2: Classifier Dashboard                              #
# ================================================================== #
import json as _json
import pandas as pd

with tab_p2:
    st.header("🤖 Phase 2 — Classical ML Query Classifier")
    st.markdown("""
**Goal:** Build a query router using classical ML — no LLM API calls, microsecond latency, explainable.

| Model | Feature Set | Why |
|---|---|---|
| Logistic Regression | TF-IDF (1–2 grams) | Fast baseline, interpretable weights |
| Random Forest | TF-IDF (1–2 grams) | Handles non-linear boundaries |
| SVM (RBF kernel) | TF-IDF (1–2 grams) | Strong on short-text classification |
""")

    st.divider()

    _cmp_path = os.path.join("classifier_model", "comparison_results.json")
    if os.path.exists(_cmp_path):
        with open(_cmp_path) as _f:
            _cmp = _json.load(_f)

        st.subheader("Model Comparison Table")
        _rows = []
        for r in _cmp["results"]:
            _rows.append({
                "Model":      ("⭐ " if r["is_best"] else "") + r["model"],
                "Accuracy":   f"{r['accuracy']:.1%}",
                "Macro F1":   f"{r['macro_f1']:.1%}",
                "5-fold CV F1": f"{r['cv_mean']:.1%} ± {r['cv_std']:.1%}",
            })
        st.dataframe(pd.DataFrame(_rows), use_container_width=True, hide_index=True)
        st.success(f"Best model: **{_cmp['best_model']}** (selected by 5-fold CV macro-F1)")

        st.divider()
        st.subheader("Per-Class F1 Breakdown")
        _per_class_rows = []
        for r in _cmp["results"]:
            row = {"Model": r["model"]}
            row.update({lbl: f"{score:.1%}" for lbl, score in r.get("per_class_f1", {}).items()})
            _per_class_rows.append(row)
        if _per_class_rows:
            st.dataframe(pd.DataFrame(_per_class_rows), use_container_width=True, hide_index=True)
    else:
        st.warning("Comparison results not found. Run: `python classifier.py` to train and generate them.")

    st.divider()
    st.subheader("🔍 Live Classifier Demo")
    _demo_q = st.text_input(
        "Try a query:",
        placeholder="e.g. What is RAG? / Summarize this / Compare FAISS vs Chroma / What's the weather?",
        key="p2_demo_input",
    )
    if _demo_q:
        _cls = pipeline.classifier.classify(_demo_q)
        _lbl, _conf = _cls["label"], _cls["confidence"]
        st.markdown(f"**Route:** {label_badge(_lbl)}&nbsp;&nbsp;**Confidence:** `{_conf:.1%}`",
                    unsafe_allow_html=True)
        with st.expander("All class scores"):
            for _l, _s in sorted(_cls["all_scores"].items(), key=lambda x: -x[1]):
                st.progress(_s, text=f"{_l}: {_s:.1%}")


# ================================================================== #
# TAB 5 — Phase 3: NER Model Dashboard                               #
# ================================================================== #
with tab_p3:
    st.header("🧠 Phase 3 — Fine-Tuned DistilBERT NER Model")
    st.markdown("""
**Goal:** Fine-tune a pre-trained transformer on NER so the app can automatically tag
entities (people, organisations, locations, misc) in retrieved document passages.

| Detail | Value |
|---|---|
| **Base model** | `distilbert-base-uncased` (66 MB, fast on CPU) |
| **Task** | Named Entity Recognition (token classification) |
| **Schema** | IOB2 — B-PER / I-PER / B-ORG / B-LOC / B-MISC / O |
| **Training data** | Synthetic CoNLL-schema dataset (300 sentences) |
| **Integration** | Auto-tags entities in every answer shown in Q&A tab |
""")

    st.divider()

    _ner_metrics_path = os.path.join("ner_model", "training_metrics.json")
    if os.path.exists(_ner_metrics_path):
        with open(_ner_metrics_path) as _f:
            _nm = _json.load(_f)

        st.subheader("Test Set Metrics")
        _mc1, _mc2, _mc3, _mc4 = st.columns(4)
        _mc1.metric("F1 Score",   f"{_nm['test_f1']:.1%}")
        _mc2.metric("Precision",  f"{_nm['test_precision']:.1%}")
        _mc3.metric("Recall",     f"{_nm['test_recall']:.1%}")
        _mc4.metric("Test Loss",  f"{_nm['test_loss']:.4f}")

        if _nm.get("epoch_metrics"):
            st.divider()
            st.subheader("Training Curves (per epoch)")
            _ep_df = pd.DataFrame(_nm["epoch_metrics"])[[col for col in
                ["epoch", "eval_loss", "eval_f1", "eval_precision", "eval_recall"]
                if col in pd.DataFrame(_nm["epoch_metrics"]).columns]]
            _ep_df = _ep_df.set_index("epoch") if "epoch" in _ep_df.columns else _ep_df
            st.line_chart(_ep_df)

        st.caption(f"Mode: `{_nm.get('mode','?')}` · Dataset: `{_nm.get('dataset','?')}` · "
                   f"Labels: {len(_nm.get('label_list', []))}")
    else:
        st.info(
            "NER model not yet trained. Run:\n\n"
            "```bash\n"
            "python finetune_ner.py\n"
            "```\n"
            "This takes ~5–10 min on CPU. Use `--full` flag on Colab for full dataset training."
        )

    st.divider()
    st.subheader("🏷️ Live NER Demo")
    _ner_input = st.text_area(
        "Paste any text to see NER tags:",
        placeholder="e.g. Geoffrey Hinton works at Google in Toronto.",
        key="p3_ner_input",
        height=100,
    )
    if _ner_input and st.button("Tag Entities", key="p3_tag_btn"):
        from rag_pipeline import _run_ner
        _entities = _run_ner(_ner_input)
        if _entities:
            _html = ""
            for _e in _entities:
                _grp = _e["entity"].split("-")[-1]
                _css = _grp if _grp in ("PER", "ORG", "LOC", "MISC") else "MISC"
                _html += (
                    f'<span class="entity-tag {_css}">'
                    f'{_e["word"]} <small>({_e["entity"]} {_e["score"]:.0%})</small>'
                    f'</span> '
                )
            st.markdown(_html, unsafe_allow_html=True)
        else:
            st.info("No entities detected (or NER model not loaded yet — run `python finetune_ner.py` first).")


# ------------------------------------------------------------------ #
# Footer                                                              #
# ------------------------------------------------------------------ #
st.divider()
st.caption(
    "Intelligent Document Assistant · "
    "Phase 1 (RAG + FAISS + re-ranking) · "
    "Phase 2 (ML query routing) · "
    "Phase 3 (DistilBERT NER) · "
    "Phase 4 (Evaluation) · "
    "Phase 5 (Streaming + Feedback + Analytics)"
)