"""
reranker.py
-----------
Job: take the top-k chunks returned by the bi-encoder (vector search) and
re-score them with a cross-encoder to get a more accurate relevance ranking.

WHY TWO STAGES (bi-encoder → cross-encoder):
  • Bi-encoder (Phase 1.2): embed query and chunks INDEPENDENTLY → fast ANN
    search over millions of vectors. But independence = less accurate: the
    model never "sees" query and chunk together when computing similarity.
  • Cross-encoder (this file): given (query, chunk) concatenated as a SINGLE
    input, the model attends across both → much better relevance judgement.
    But it's O(n) inference per pair, so we can only run it on a small
    candidate set (top 4–20 from the bi-encoder), not the whole corpus.

This two-stage pattern is production-standard (used by Bing, Google, Elastic).
Showing you implemented it is a strong interview talking point.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  - Trained on Microsoft MARCO passage ranking benchmark
  - ~80MB, CPU-friendly, free via sentence-transformers
  - Outputs a relevance score (higher = more relevant) — NOT a probability
"""

from sentence_transformers.cross_encoder import CrossEncoder

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self):
        print(f"Loading cross-encoder '{CROSS_ENCODER_MODEL}'...")
        self.model = CrossEncoder(CROSS_ENCODER_MODEL)

    def rerank(self, question: str, chunks: list[dict], top_n: int = 3) -> list[dict]:
        """
        Re-score `chunks` against `question` with the cross-encoder and
        return the top_n most relevant ones, sorted best-first.

        Each chunk dict must have at least a 'text' key (standard output
        from VectorStore.query() and FAISSStore.query()).
        """
        if not chunks:
            return []

        # Build (query, passage) pairs for the cross-encoder
        pairs  = [(question, c["text"]) for c in chunks]
        scores = self.model.predict(pairs)   # numpy array of float scores

        # Attach scores and sort descending (higher = more relevant)
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)

        reranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)
        return reranked[:top_n]


if __name__ == "__main__":
    # Quick smoke-test with fake chunks
    reranker = Reranker()
    fake_chunks = [
        {"text": "RAG combines retrieval with generation to ground LLM answers.",   "source": "doc1.pdf"},
        {"text": "The capital of France is Paris.",                                  "source": "doc2.txt"},
        {"text": "Transformers use self-attention to process sequences in parallel.","source": "doc3.pdf"},
    ]
    ranked = reranker.rerank("What is retrieval-augmented generation?", fake_chunks, top_n=2)
    for r in ranked:
        print(f"score={r['rerank_score']:.3f}  source={r['source']}")
        print("  ", r["text"][:100])
