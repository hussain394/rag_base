"""
rag_pipeline.py  (Phase 1 + 2 + 3 + 5 integration)
---------------------------------------------------
Job: single entry point that ties together:
  • Retrieval    (VectorStore — Phase 1.2)
  • Re-ranking   (CrossEncoder — Phase 1.3)
  • Routing      (QueryClassifier — Phase 2)
  • Generation   (Groq LLM — Phase 1.4)
  • Streaming    (token-by-token output — Phase 5)
  • NER tagging  (fine-tuned DistilBERT — Phase 3)

Routing logic (Phase 2):
  factual_lookup  -> retrieve top-k, rerank, generate grounded answer
  summarization   -> retrieve more chunks (top 8), map-reduce prompt
  analytical      -> retrieve + multi-step reasoning prompt
  out_of_scope    -> immediate polite fallback (no LLM call)
"""

import os
from dotenv import load_dotenv
from groq import Groq

from vector_store import VectorStore
from generation import generate_answer, stream_answer, build_prompt
from reranker import Reranker
from classifier import QueryClassifier

load_dotenv()

# Optional: load NER tagger if model exists (Phase 3)
_ner_tagger = None
NER_MODEL_DIR = "ner_model"

def _get_ner_tagger():
    global _ner_tagger
    if _ner_tagger is not None:
        return _ner_tagger
    if os.path.exists(NER_MODEL_DIR):
        try:
            from transformers import pipeline as hf_pipeline
            _ner_tagger = hf_pipeline(
                "ner",
                model=NER_MODEL_DIR,
                aggregation_strategy="simple",
            )
            print("NER tagger loaded from disk.")
        except Exception as e:
            print(f"NER tagger load failed (skipping): {e}")
    return _ner_tagger


# Groq client for specialised prompts (analytical / summarization)
_groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL_NAME    = "llama-3.1-8b-instant"

ANALYTICAL_SYSTEM_PROMPT = """You are an expert research analyst. You will be given context \
from documents and a question requiring analysis, comparison, or multi-step reasoning. \
Think step-by-step: first lay out the key facts from the context, then reason across them, \
then give your conclusion. Always cite which source (Source N) you drew each point from. \
Do NOT use knowledge outside the provided context."""

SUMMARIZATION_SYSTEM_PROMPT = """You are a skilled summarizer. You will be given text from \
multiple document chunks. Produce a coherent, well-structured summary that captures the main \
ideas, key findings, and important details. Use bullet points where appropriate. \
Do NOT add information not present in the provided text."""


def _generate_analytical(question: str, chunks: list[dict]) -> str:
    """Multi-step reasoning prompt for analytical queries."""
    user_prompt = build_prompt(question, chunks)
    response = _groq_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": ANALYTICAL_SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=700,
    )
    return response.choices[0].message.content


def _generate_summary(chunks: list[dict]) -> str:
    """Map-reduce style summarization over many chunks."""
    combined_text = "\n\n".join(
        f"[Source {i+1}: {c['source']}]\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    prompt = f"Summarize the following document content:\n\n{combined_text}"
    response = _groq_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SUMMARIZATION_SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.2,
        max_tokens=700,
    )
    return response.choices[0].message.content


def _run_ner(text: str) -> list[dict]:
    """Run NER on a text snippet, return entity list (Phase 3)."""
    tagger = _get_ner_tagger()
    if tagger is None:
        return []
    try:
        entities = tagger(text[:512])   # limit to avoid token overflow
        return [{"entity": e["entity_group"], "word": e["word"], "score": round(e["score"], 3)}
                for e in entities]
    except Exception:
        return []


class RAGPipeline:
    def __init__(self, use_reranker: bool = True):
        self.store      = VectorStore()
        self.reranker   = Reranker() if use_reranker else None
        self.classifier = QueryClassifier()
        self._use_reranker = use_reranker

    def ingest(self, chunks):
        self.store.add_chunks(chunks)

    def ask(self, question: str, top_k: int = 4) -> dict:
        """
        Full routed RAG flow:
          1. Classify query → label + confidence
          2. Route to appropriate retrieval + generation strategy
          3. Optionally re-rank retrieved chunks
          4. Return answer, sources, label, confidence
        """
        # --- Step 1: Classify ---
        classification = self.classifier.classify(question)
        label      = classification["label"]
        confidence = classification["confidence"]

        # --- Step 2: Short-circuit for out-of-scope ---
        if label == "out_of_scope":
            return {
                "answer": (
                    "I'm sorry, that question appears to be outside the scope of the "
                    "uploaded documents. Please ask me something related to the content "
                    "you have ingested."
                ),
                "sources": [],
                "query_label": label,
                "confidence": confidence,
                "all_scores": classification["all_scores"],
                "entities": [],
            }

        # --- Step 3: Retrieve ---
        # Summarization benefits from more context; factual/analytical stay lean
        retrieve_k = 8 if label == "summarization" else max(top_k, 4)
        retrieved  = self.store.query(question, top_k=retrieve_k)

        # --- Step 4: Re-rank (if enabled and label warrants it) ---
        if self._use_reranker and self.reranker and label != "summarization":
            retrieved = self.reranker.rerank(question, retrieved, top_n=top_k)

        # --- Step 5: Generate ---
        if label == "summarization":
            answer = _generate_summary(retrieved)
        elif label == "analytical":
            answer = _generate_analytical(question, retrieved)
        else:  # factual_lookup (default)
            answer = generate_answer(question, retrieved)

        # --- Step 6: NER on the answer (Phase 3 integration) ---
        entities = _run_ner(answer)

        return {
            "answer":      answer,
            "sources":     [
                {
                    "source":       r["source"],
                    "distance":     round(r.get("distance", 0.0), 4),
                    "rerank_score": round(r.get("rerank_score", 0.0), 4),
                    "text":         r["text"],           # full text for eval metrics
                    "text_preview": r["text"][:200],     # truncated for UI display
                }
                for r in retrieved
            ],
            "query_label": label,
            "confidence":  confidence,
            "all_scores":  classification["all_scores"],
            "entities":    entities,
        }

    def stream_ask(self, question: str, top_k: int = 4) -> dict:
        """
        Phase 5: streaming version of ask().
        Returns a dict with:
          - 'metadata'  : classification + sources (available immediately)
          - 'stream'    : a generator that yields answer tokens one by one
        Use in Streamlit with st.write_stream(result['stream']).
        """
        classification = self.classifier.classify(question)
        label      = classification["label"]
        confidence = classification["confidence"]

        OUT_OF_SCOPE_MSG = (
            "I'm sorry, that question appears to be outside the scope of the "
            "uploaded documents. Please ask me something related to the content "
            "you have ingested."
        )

        if label == "out_of_scope":
            def _oos_gen():
                yield OUT_OF_SCOPE_MSG
            return {
                "metadata": {
                    "query_label": label,
                    "confidence":  confidence,
                    "all_scores":  classification["all_scores"],
                    "sources":     [],
                    "entities":    [],
                },
                "stream": _oos_gen(),
            }

        retrieve_k = 8 if label == "summarization" else max(top_k, 4)
        retrieved  = self.store.query(question, top_k=retrieve_k)

        if self._use_reranker and self.reranker and label != "summarization":
            retrieved = self.reranker.rerank(question, retrieved, top_n=top_k)

        # Only factual_lookup streams natively; others fall back to full response
        if label == "factual_lookup":
            token_stream = stream_answer(question, retrieved)
        elif label == "summarization":
            full = _generate_summary(retrieved)
            def _wrap():
                yield full
            token_stream = _wrap()
        else:
            full = _generate_analytical(question, retrieved)
            def _wrap2():
                yield full
            token_stream = _wrap2()

        sources = [
            {
                "source":       r["source"],
                "distance":     round(r.get("distance", 0.0), 4),
                "rerank_score": round(r.get("rerank_score", 0.0), 4),
                "text":         r["text"][:200],
            }
            for r in retrieved
        ]

        return {
            "metadata": {
                "query_label": label,
                "confidence":  confidence,
                "all_scores":  classification["all_scores"],
                "sources":     sources,
                "entities":    [],   # NER runs post-stream in the UI
            },
            "stream": token_stream,
        }


if __name__ == "__main__":
    from ingestion import load_and_chunk_directory

    pipeline = RAGPipeline()

    if pipeline.store.count() == 0:
        chunks = load_and_chunk_directory("sample_docs")
        pipeline.ingest(chunks)

    test_questions = [
        "What is the transformer architecture based on?",    # factual
        "Summarize all the documents.",                       # summarization
        "Compare FAISS and ChromaDB.",                        # analytical
        "What is the weather today?",                         # out_of_scope
    ]
    for q in test_questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        result = pipeline.ask(q)
        print(f"Route: {result['query_label']} (conf={result['confidence']:.2%})")
        print(f"Answer: {result['answer'][:300]}...")
        if result["entities"]:
            print(f"Entities: {result['entities']}")