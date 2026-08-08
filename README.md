# Intelligent Document / Research Assistant

> A full-stack AI system combining RAG, classical ML, and fine-tuned deep learning — built entirely with free tools, designed as a strong placement/internship portfolio project.

[![Live Demo](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-orange)](https://huggingface.co/spaces)
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────┐
│  Query Classifier (Phase 2) │  ← TF-IDF + SVM (81.4% CV F1)
│  factual / summarize /      │
│  analytical / out-of-scope  │
└────────────┬────────────────┘
             │ routes to ──────────────────────────────────┐
             ▼                                             │
┌─────────────────────────┐                   ┌───────────────────┐
│  Vector Retrieval       │                   │  Out-of-scope     │
│  ChromaDB (Phase 1.2)   │                   │  Polite fallback  │
│  FAISS alternative      │                   └───────────────────┘
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Cross-Encoder Reranker │  ← ms-marco-MiniLM-L-6-v2 (Phase 1.3)
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  LLM Generation (Groq)  │  ← llama-3.1-8b-instant (Phase 1.4)
│  Streaming token output │  ← Phase 5
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  NER Tagger (Phase 3)   │  ← fine-tuned DistilBERT / CoNLL-2003
└────────────┬────────────┘
             │
             ▼
         Streamlit UI  →  Feedback DB (SQLite)  →  Analytics Dashboard
```

---

## Features by Phase

| Phase | Feature | Status |
|---|---|---|
| 0 | Setup, environment, sample docs | ✅ Done |
| 1 | PDF/TXT ingestion, chunking, ChromaDB, FAISS, re-ranking, citations | ✅ Done |
| 2 | Query classifier (LR / RF / **SVM**) + smart routing | ✅ Done |
| 3 | DistilBERT NER fine-tuning on CoNLL-2003, entity tagging | ✅ Done |
| 4 | Eval framework: faithfulness, answer relevance, context precision/recall | ✅ Done |
| 5 | Streaming responses, 👍/👎 feedback → SQLite, analytics dashboard | ✅ Done |

---

## Tech Stack (all free)

| Component | Tool |
|---|---|
| LLM inference | Groq API (`llama-3.1-8b-instant`) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector DB | ChromaDB (primary) + FAISS (internals demo) |
| ML routing | scikit-learn — TF-IDF + SVM |
| Fine-tuning | Hugging Face `transformers` + Colab free GPU |
| UI | Streamlit |
| Feedback store | SQLite (stdlib) |
| Experiment tracking | Weights & Biases (free tier) |
| Deployment | Hugging Face Spaces |

---

## Quick Start

```bash
# 1. Clone & enter
git clone https://github.com/YOUR_USERNAME/rag-document-assistant
cd rag-document-assistant

# 2. Virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Groq API key
echo GROQ_API_KEY=your_key_here > .env

# 5. Run the app
streamlit run app.py
```

Then open **http://localhost:8501**, upload PDFs or click **Load sample_docs**, and start asking questions.

---

## Project Structure

```
rag_project/
├── ingestion.py          # PDF/TXT loader + chunking (Phase 1.1)
├── vector_store.py       # ChromaDB vector store (Phase 1.2)
├── faiss_store.py        # FAISS raw index (Phase 1.2)
├── reranker.py           # Cross-encoder re-ranking (Phase 1.3)
├── generation.py         # Groq LLM + streaming (Phase 1.4 + 5)
├── classifier.py         # TF-IDF + ML query classifier (Phase 2)
├── rag_pipeline.py       # Integrated pipeline: route → retrieve → rerank → generate
├── finetune_ner.py       # DistilBERT NER fine-tuning script (Phase 3)
├── feedback_db.py        # SQLite feedback & analytics DB (Phase 5)
├── app.py                # Streamlit UI — Q&A + Analytics + Evaluation tabs
├── eval/
│   ├── eval_set.json     # 25 ground-truth QA pairs (Phase 4)
│   ├── eval_pipeline.py  # Faithfulness / relevance / precision / recall metrics
│   └── eval_results.json # Generated after running eval_pipeline.py
├── sample_docs/          # Put your PDF/TXT files here
├── requirements.txt
└── .env                  # GROQ_API_KEY (not committed)
```

---

## Running the Evaluation (Phase 4)

```bash
# Make sure sample_docs is ingested first, then:
python -m eval.eval_pipeline
```

This tests 3 retrieval configurations (k=4 no-rerank, k=4 rerank, k=8 rerank) across 25 QA pairs and prints a comparison table + saves `eval/eval_results.json`.

Example output:
```
Config             Faith    Rel   Prec  Recall  Latency
k=4, no-rerank     0.612  0.581  0.500   0.614    1840ms
k=4, rerank        0.641  0.598  0.583   0.629    2210ms
k=8, rerank        0.653  0.601  0.562   0.648    2890ms
```

---

## Fine-Tuning NER (Phase 3)

```bash
# Quick local test (200 training examples, CPU, ~3 min):
python finetune_ner.py

# Full training (entire CoNLL-2003, GPU — run on Colab):
python finetune_ner.py --full
```

Copy the resulting `ner_model/` folder into the project root. The app will auto-load it.

---

## Interview Talking Points

- **RAG architecture end-to-end** — why retrieval grounds LLMs and reduces hallucination
- **Two-stage retrieval** — bi-encoder (fast ANN) → cross-encoder (accurate re-ranking)
- **Chunking strategy trade-offs** — fixed-size vs semantic, chunk size vs overlap
- **Vector search internals** — cosine similarity, L2 normalisation, FAISS IndexFlatIP vs IVF
- **Classical ML model selection** — TF-IDF features, LR vs RF vs SVM, 5-fold CV
- **Fine-tuning process** — dataset preparation (CoNLL-2003), tokenisation alignment, seqeval F1
- **RAG evaluation metrics** — faithfulness, answer relevance, context precision/recall
- **Streaming responses** — Groq stream=True, Streamlit st.write_stream()
- **Full-stack ownership** — data → model → API → UI → feedback loop → analytics

---

## License

MIT — free to use and adapt for your own portfolio.
