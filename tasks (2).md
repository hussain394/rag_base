# Intelligent Document/Research Assistant — Project Plan

**Goal:** Build a multi-module AI system combining RAG, LLMs, fine-tuned DL models, and classical ML — fully with free tools — as a strong placement project.

**Tech stack (all free):**
- LLM inference: Groq API / Google AI Studio (Gemini) / Ollama (local: Llama 3, Mistral, Phi-3)
- Embeddings: sentence-transformers (`all-MiniLM-L6-v2`) or Gemini `text-embedding-004`
- Vector DB: ChromaDB (primary) / FAISS (for internals learning)
- RAG framework: LlamaIndex or LangChain
- Fine-tuning: Hugging Face `transformers`, `datasets`, `peft` (LoRA) + Google Colab free GPU (T4)
- Classical ML: scikit-learn
- UI: Streamlit or Gradio
- Deployment: Hugging Face Spaces (free hosting)
- Experiment tracking: Weights & Biases (free tier)
- Version control: GitHub

---

## Phase 0 — Setup & Environment (Day 1)

- [ ] Create GitHub repo, add README skeleton, MIT license, `.gitignore`
- [ ] Set up Python virtual environment (`venv` or `conda`)
- [ ] Install core libraries: `langchain`/`llama-index`, `chromadb`, `sentence-transformers`, `scikit-learn`, `transformers`, `datasets`, `peft`, `streamlit`, `groq`/`google-generativeai`
- [ ] Create free accounts: Groq, Google AI Studio, Hugging Face, Weights & Biases, Hugging Face Spaces
- [ ] Set up Google Colab notebook (for GPU-based fine-tuning later)
- [ ] Decide on document domain/dataset (e.g., research papers, company policy docs, textbooks, news articles) — pick something you can talk about in interviews
- [ ] Collect 15–30 sample PDFs/docs for your knowledge base

**Deliverable:** Working repo + environment + chosen dataset

---

## Phase 1 — Core RAG Pipeline (Days 2–5)

### 1.1 Document Ingestion
- [ ] Write loader for PDFs/text/docx (use `PyPDF2`/`pdfplumber` or LlamaIndex's `SimpleDirectoryReader`)
- [ ] Implement chunking strategy (start with fixed-size + overlap, e.g., 500 tokens / 50 overlap)
- [ ] Experiment with at least one alternate chunking strategy (semantic/sentence-based) — you'll want to compare these in your report

### 1.2 Embedding & Vector Store
- [ ] Generate embeddings using `sentence-transformers`
- [ ] Store in ChromaDB (persist locally)
- [ ] Also implement a raw FAISS version for a subset — helps you explain "how vector search actually works" (cosine similarity, ANN, index types)

### 1.3 Retrieval
- [ ] Implement top-k similarity search
- [ ] Add a re-ranking step (optional but impressive): use a cross-encoder (`sentence-transformers` CrossEncoder) to re-rank retrieved chunks

### 1.4 Generation
- [ ] Connect retrieved context + user query to an LLM (Groq/Gemini/Ollama)
- [ ] Write a solid prompt template: instructions + context + question + "answer only from context, cite source"
- [ ] Add citation logic — track which chunk/document each answer came from

### 1.5 Basic UI
- [ ] Build a Streamlit/Gradio interface: upload docs, ask questions, see answer + cited sources

**Deliverable:** Working end-to-end RAG chatbot over your document set with source citations

---

## Phase 2 — Classical ML Layer (Days 6–8)

Goal: show you can build ML systems beyond calling an LLM.

- [x] Design a **query classifier**: categories like `factual_lookup`, `summarization`, `analytical/comparison`, `out_of_scope`
- [x] Manually label ~150–300 sample queries (or generate synthetic ones using an LLM, then clean them)
- [x] Feature engineering: TF-IDF or sentence embeddings as features
- [x] Train multiple models: Logistic Regression, Random Forest, SVM — compare accuracy/F1
- [x] Pick the best model, save with `joblib`/`pickle`
- [x] Integrate into the pipeline: classifier decides routing —
  - factual_lookup → standard RAG
  - summarization → different prompt/pipeline (map-reduce summarization over full doc)
  - analytical → RAG + multi-step reasoning prompt
  - out_of_scope → polite fallback message
- [x] Log classifier confidence scores for later analysis

**Deliverable:** Query router with a classical ML model + comparison table of model performance

---

## Phase 3 — Fine-Tuned DL/NLP Component (Days 9–13)

Goal: prove you can train something yourself, not just prompt.

- [x] Choose a task relevant to your document domain, e.g.:
  - Named Entity Recognition (extract key entities from docs)
  - Topic classification
  - Sentiment/stance classification (if docs are reviews/news)
- [x] Prepare/label a small dataset (100–500 examples) — use existing Hugging Face datasets if domain-matched, or generate labels with an LLM + manual review
- [x] Fine-tune `distilbert-base-uncased` (or similar small model) using Hugging Face `transformers` on Colab free GPU
- [x] Track training with Weights & Biases (loss curves, eval metrics)
- [x] Evaluate: accuracy, F1, confusion matrix
- [ ] Also try LoRA fine-tuning on a small open LLM (e.g., using `peft` on a model like `Phi-3-mini` or `Llama-3.2-1B`) for a lightweight generation task (e.g., domain-specific summarization) — optional stretch, but strong differentiator
- [x] Integrate the fine-tuned model into the pipeline (e.g., auto-tag documents with entities/topics on ingestion, shown in the UI)

**Deliverable:** A model you trained from scratch/fine-tuned, with metrics, integrated into the app

---

## Phase 4 — Evaluation Framework (Days 14–16)

This is the part almost no student does — do this well and it'll stand out heavily.

- [x] Build a small eval set: 20–30 question-answer pairs with ground truth
- [x] Implement/measure RAG-specific metrics:
  - Faithfulness (does the answer stay grounded in retrieved context?)
  - Answer relevance
  - Context precision/recall
  - Use `ragas` library (free, open source) if possible, or hand-roll simplified versions
- [x] Compare retrieval strategies from Phase 1 (chunk size, re-ranking on/off) using these metrics — produce a small results table
- [x] Evaluate classifier and fine-tuned model separately (already partially done in Phase 2/3, consolidate here)
- [x] Write up findings: what worked, what didn't, why

**Deliverable:** Evaluation report/notebook with metrics and comparison tables — this becomes a key talking point in interviews

---

## Phase 5 — Polish, Feedback Loop & Deployment (Days 17–20)

- [x] Add a feedback mechanism in UI (👍/👎 on answers), log to a local file/SQLite DB
- [x] Add basic analytics view: query volume, classifier distribution, feedback trends (simple Streamlit dashboard)
- [x] Add streaming responses (token-by-token) in the UI for better UX
- [x] Clean up code: modularize into `ingestion/`, `retrieval/`, `classification/`, `finetune/`, `eval/`, `app/`
- [x] Write a strong README: architecture diagram, setup instructions, screenshots, demo GIF
- [ ] Deploy on Hugging Face Spaces (free) — get a live shareable link
- [ ] Record a 2–3 min demo video (for LinkedIn/resume)

**Deliverable:** Deployed, demoable app + polished GitHub repo + demo video

---

## Bonus Tasks (if time permits — great for standing out further)

- [ ] **Multi-modal RAG**: allow image/table extraction from PDFs (e.g., using `unstructured` library) and query over them
- [ ] **Agentic layer**: add a simple agent (LangChain/LlamaIndex agent) that can decide to call tools — e.g., web search fallback when docs don't have the answer
- [ ] **Conversation memory**: multi-turn chat with context carried across turns
- [ ] **Guardrails**: add basic prompt-injection/jailbreak detection on user queries (simple keyword + classifier-based)
- [ ] **Quantization**: run a quantized local LLM (GGUF via Ollama) and compare latency/quality vs API-based LLMs
- [ ] **A/B testing framework**: compare two prompt templates or two chunking strategies with the eval set from Phase 4
- [ ] **Dockerize** the app for reproducibility
- [ ] **CI pipeline** (GitHub Actions, free for public repos) running basic tests on push

---

## Interview Talking Points This Project Gives You

- RAG architecture end-to-end + why RAG over fine-tuning for factual grounding
- Chunking strategy trade-offs and their measured impact
- Vector search internals (cosine similarity, ANN indexes, FAISS vs Chroma)
- Classical ML model selection and comparison (not just "I used sklearn")
- Fine-tuning process: dataset prep, training, evaluation, LoRA/PEFT efficiency
- RAG evaluation metrics — most candidates cannot discuss this at all
- Prompt engineering decisions and their effect on output quality
- Full-stack ownership: data → model → API → UI → deployment

---

## Suggested Timeline Summary

| Phase | Focus | Days |
|---|---|---|
| 0 | Setup | 1 |
| 1 | Core RAG | 2–5 |
| 2 | Classical ML router | 6–8 |
| 3 | Fine-tuned DL model | 9–13 |
| 4 | Evaluation framework | 14–16 |
| 5 | Polish + Deploy | 17–20 |
| Bonus | Stretch goals | ongoing/as time allows |

Total: ~3 weeks for a complete, interview-ready project. Can be compressed to ~10 days by trimming bonus tasks and Phase 3's LoRA stretch goal.
