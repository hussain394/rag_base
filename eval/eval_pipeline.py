"""
eval_pipeline.py  (Phase 4 — Evaluation Framework)
----------------------------------------------------
Implements RAG-specific evaluation metrics WITHOUT ragas (no extra deps):

  1. FAITHFULNESS
     Does the answer stay grounded in the retrieved context?
     Method: compute sentence-embedding cosine similarity between
     the generated answer and the concatenated retrieved chunks.
     Score in [0, 1]; higher = more faithful.

  2. ANSWER RELEVANCE
     Is the answer relevant to the question?
     Method: cosine similarity between answer embedding and query embedding.
     Score in [0, 1]; higher = more relevant.

  3. CONTEXT PRECISION
     Of the retrieved chunks, what fraction actually contain information
     relevant to the ground truth?
     Method: for each chunk, compute similarity to ground truth; count as
     "precise" if above a threshold.

  4. CONTEXT RECALL
     Does the union of retrieved chunks cover the ground truth?
     Method: cosine similarity of concatenated chunks to ground truth.
     Score in [0, 1]; higher = better recall.

WHY HAND-ROLLED:
  ragas requires an LLM API for its LLM-based metrics and has complex deps.
  Our embedding-based approximations are fast, free, and explainable —
  exactly what you want for a portfolio project you need to discuss.
"""

import json
import os
import time
import numpy as np
from sentence_transformers import SentenceTransformer

EVAL_SET_PATH = os.path.join(os.path.dirname(__file__), "eval_set.json")
RESULTS_PATH  = os.path.join(os.path.dirname(__file__), "eval_results.json")

EMBED_MODEL = "all-MiniLM-L6-v2"
PRECISION_THRESHOLD = 0.45   # cosine sim above which a chunk counts as "precise"


class RAGEvaluator:
    def __init__(self):
        print(f"Loading evaluator embedding model '{EMBED_MODEL}'...")
        self.embedder = SentenceTransformer(EMBED_MODEL)

    # ---------------------------------------------------------------- #
    # Core metric functions                                             #
    # ---------------------------------------------------------------- #

    def _cos_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        a = a / (np.linalg.norm(a) + 1e-9)
        b = b / (np.linalg.norm(b) + 1e-9)
        return float(np.dot(a, b))

    def faithfulness(self, answer: str, chunks: list[dict]) -> float:
        """
        Similarity between the answer and the retrieved context.
        High score → answer is grounded in the retrieved text.
        """
        if not chunks or not answer.strip():
            return 0.0
        context = " ".join(c["text"] for c in chunks)
        ans_emb  = self.embedder.encode(answer)
        ctx_emb  = self.embedder.encode(context)
        return round(self._cos_sim(ans_emb, ctx_emb), 4)

    def answer_relevance(self, question: str, answer: str) -> float:
        """
        Similarity between the answer and the original question.
        High score → answer addresses what was asked.
        """
        if not answer.strip():
            return 0.0
        q_emb   = self.embedder.encode(question)
        ans_emb = self.embedder.encode(answer)
        return round(self._cos_sim(q_emb, ans_emb), 4)

    def context_precision(self, ground_truth: str, chunks: list[dict],
                          threshold: float = PRECISION_THRESHOLD) -> float:
        """
        Fraction of retrieved chunks that are relevant to the ground truth.
        High score → retrieval is precise (not noisy).
        """
        if not chunks:
            return 0.0
        gt_emb = self.embedder.encode(ground_truth)
        hits = sum(
            1 for c in chunks
            if self._cos_sim(self.embedder.encode(c["text"]), gt_emb) >= threshold
        )
        return round(hits / len(chunks), 4)

    def context_recall(self, ground_truth: str, chunks: list[dict]) -> float:
        """
        How well does the union of retrieved chunks cover the ground truth?
        High score → important information from the GT was retrieved.
        """
        if not chunks:
            return 0.0
        context = " ".join(c["text"] for c in chunks)
        gt_emb  = self.embedder.encode(ground_truth)
        ctx_emb = self.embedder.encode(context)
        return round(self._cos_sim(gt_emb, ctx_emb), 4)

    # ---------------------------------------------------------------- #
    # Full eval run                                                     #
    # ---------------------------------------------------------------- #

    def evaluate(self, pipeline, config_name: str = "default", top_k: int = 4) -> dict:
        """
        Run the pipeline over the eval set and compute all metrics.
        `pipeline` must have an `.ask(question)` method returning a dict
        with 'answer' and 'sources' keys.
        """
        with open(EVAL_SET_PATH) as f:
            eval_set = json.load(f)

        per_item   = []
        skip_count = 0

        for i, item in enumerate(eval_set):
            q  = item["question"]
            gt = item["ground_truth"]
            print(f"  [{i+1:02d}/{len(eval_set)}] {q[:60]}...", flush=True)

            t0     = time.time()
            result = pipeline.ask(q, top_k=top_k)
            latency = round((time.time() - t0) * 1000)

            answer = result.get("answer", "")
            chunks = result.get("sources", [])

            # Out-of-scope queries are unfair to evaluate — skip
            if result.get("query_label") == "out_of_scope":
                skip_count += 1
                continue

            faith   = self.faithfulness(answer, chunks)
            rel     = self.answer_relevance(q, answer)
            prec    = self.context_precision(gt, chunks)
            recall  = self.context_recall(gt, chunks)

            per_item.append({
                "question":        q,
                "query_label":     result.get("query_label", "?"),
                "faithfulness":    faith,
                "answer_relevance":rel,
                "context_precision": prec,
                "context_recall":  recall,
                "latency_ms":      latency,
            })

        if not per_item:
            return {"config": config_name, "error": "No evaluable items"}

        def avg(key):
            return round(np.mean([x[key] for x in per_item]), 4)

        summary = {
            "config":             config_name,
            "n_evaluated":        len(per_item),
            "n_skipped":          skip_count,
            "faithfulness":       avg("faithfulness"),
            "answer_relevance":   avg("answer_relevance"),
            "context_precision":  avg("context_precision"),
            "context_recall":     avg("context_recall"),
            "avg_latency_ms":     int(np.mean([x["latency_ms"] for x in per_item])),
            "per_item":           per_item,
        }
        return summary


# ------------------------------------------------------------------ #
# Retrieval strategy comparison                                       #
# ------------------------------------------------------------------ #

def compare_retrieval_strategies():
    """
    Compare different pipeline configurations and produce a results table.
    Runs evaluation for:
      A) top_k=4, no reranker
      B) top_k=4, with reranker
      C) top_k=8, with reranker
    """
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from rag_pipeline import RAGPipeline
    from ingestion import load_and_chunk_directory
    from vector_store import VectorStore
    import chromadb

    EVAL_COLLECTION = "eval_documents"
    DB_PATH = "chroma_db"

    print("Setting up isolated eval vector store...", flush=True)
    # Use a dedicated collection that won't touch the user's main 'documents' collection
    eval_client = chromadb.PersistentClient(path=DB_PATH)
    try:
        eval_client.delete_collection(EVAL_COLLECTION)
    except Exception:
        pass
    eval_col = eval_client.get_or_create_collection(EVAL_COLLECTION)

    # Build a minimal VectorStore wrapper pointing to the eval collection
    class EvalVectorStore(VectorStore):
        def __init__(self):
            from sentence_transformers import SentenceTransformer
            print("Loading embedding model for eval store...", flush=True)
            self.embedder   = SentenceTransformer("all-MiniLM-L6-v2")
            self.client     = eval_client
            self.collection = eval_col

    class EvalPipeline(RAGPipeline):
        def __init__(self, use_reranker: bool):
            self.store       = EvalVectorStore()
            from reranker import Reranker
            from classifier import QueryClassifier
            self.reranker    = Reranker() if use_reranker else None
            self.classifier  = QueryClassifier()
            self._use_reranker = use_reranker

    # Ingest ml_basics.txt into the isolated eval collection
    eval_chunks = load_and_chunk_directory("sample_docs")
    tmp = EvalPipeline(use_reranker=False)
    tmp.ingest(eval_chunks)
    print(f"Eval store ready: {len(eval_chunks)} chunks ingested.", flush=True)

    evaluator = RAGEvaluator()
    configs   = [
        {"name": "k=4, no-rerank",  "top_k": 4, "reranker": False},
        {"name": "k=4, rerank",     "top_k": 4, "reranker": True},
        {"name": "k=8, rerank",     "top_k": 8, "reranker": True},
    ]

    all_results = []
    for cfg in configs:
        print(f"\n{'='*55}", flush=True)
        print(f"Config: {cfg['name']}", flush=True)
        print("="*55, flush=True)
        pipe   = EvalPipeline(use_reranker=cfg["reranker"])
        result = evaluator.evaluate(pipe, config_name=cfg["name"], top_k=cfg["top_k"])
        all_results.append(result)

    # Save results
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)

    # Print comparison table
    print("\n", flush=True)
    print("=" * 80, flush=True)
    print("RETRIEVAL STRATEGY COMPARISON", flush=True)
    print("=" * 80, flush=True)
    hdr = f"{'Config':<18} {'Faith':>7} {'Rel':>7} {'Prec':>7} {'Recall':>7} {'Latency':>9}"
    print(hdr, flush=True)
    print("-" * 60, flush=True)
    for r in all_results:
        if "error" in r:
            print(f"{r['config']:<18}  ERROR: {r['error']}", flush=True)
            continue
        print(
            f"{r['config']:<18} "
            f"{r['faithfulness']:>7.3f} "
            f"{r['answer_relevance']:>7.3f} "
            f"{r['context_precision']:>7.3f} "
            f"{r['context_recall']:>7.3f} "
            f"{r['avg_latency_ms']:>7}ms",
            flush=True
        )
    print(f"\nResults saved to {RESULTS_PATH}", flush=True)
    return all_results


if __name__ == "__main__":
    results = compare_retrieval_strategies()
