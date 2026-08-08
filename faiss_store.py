"""
faiss_store.py
--------------
Job: a FAISS-based alternative vector store.

WHY FAISS:
ChromaDB abstracts away the details (metadata store, persistence, distance
metric choices). FAISS is the raw building block: just a numpy array of
vectors and an ANN index on top of it. Implementing this shows interviewers
you understand HOW vector search actually works:

  - Vectors are L2-normalised then stored in a flat index (IndexFlatIP)
    which computes exact inner-product (cosine) similarity — brute force,
    O(n) but always correct and fast enough for datasets up to ~100k chunks.
  - For millions of vectors you'd swap IndexFlatIP for IndexIVFPQ (inverted
    file + product quantisation) to trade a little accuracy for huge speed.

The trade-off vs ChromaDB:
  + No external dependencies beyond faiss-cpu + numpy
  + Lower-level = easier to explain the maths
  - Must serialise manually (index file + metadata pickle)
  - No built-in metadata filtering
"""

import os
import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ingestion import Chunk

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
FAISS_INDEX_PATH = "faiss_index/index.faiss"
FAISS_META_PATH  = "faiss_index/metadata.pkl"


class FAISSStore:
    """Flat cosine-similarity FAISS index with in-memory metadata."""

    def __init__(self):
        print(f"Loading embedding model '{EMBED_MODEL_NAME}'...")
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)
        self.dim = self.embedder.get_sentence_embedding_dimension()

        # IndexFlatIP = exact inner product (= cosine after L2 normalisation)
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata: list[dict] = []  # parallel list: metadata[i] <-> index vector i

        # Load from disk if a saved index already exists
        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_META_PATH):
            self._load()

    # ------------------------------------------------------------------ #
    # Persistence helpers                                                  #
    # ------------------------------------------------------------------ #

    def _save(self):
        os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
        faiss.write_index(self.index, FAISS_INDEX_PATH)
        with open(FAISS_META_PATH, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"FAISS index saved ({self.index.ntotal} vectors).")

    def _load(self):
        self.index = faiss.read_index(FAISS_INDEX_PATH)
        with open(FAISS_META_PATH, "rb") as f:
            self.metadata = pickle.load(f)
        print(f"FAISS index loaded ({self.index.ntotal} vectors).")

    # ------------------------------------------------------------------ #
    # Indexing                                                             #
    # ------------------------------------------------------------------ #

    def add_chunks(self, chunks: list[Chunk]):
        """Embed chunks, L2-normalise, add to FAISS index, save to disk."""
        if not chunks:
            return

        texts = [c.text for c in chunks]
        vecs  = self.embedder.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        vecs  = np.array(vecs, dtype="float32")

        self.index.add(vecs)
        for c in chunks:
            self.metadata.append({"source": c.source, "chunk_id": c.chunk_id, "text": c.text})

        self._save()
        print(f"Added {len(chunks)} chunks to FAISS index.")

    # ------------------------------------------------------------------ #
    # Querying                                                             #
    # ------------------------------------------------------------------ #

    def query(self, question: str, top_k: int = 4) -> list[dict]:
        """Return top_k chunks sorted by cosine similarity (descending score)."""
        if self.index.ntotal == 0:
            return []

        q_vec = self.embedder.encode([question], normalize_embeddings=True)
        q_vec = np.array(q_vec, dtype="float32")

        # scores: inner product (cosine similarity after normalisation), higher = more similar
        scores, indices = self.index.search(q_vec, top_k)

        hits = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:        # FAISS returns -1 when fewer vectors than top_k exist
                continue
            meta = self.metadata[idx]
            hits.append({
                "text":   meta["text"],
                "source": meta["source"],
                "score":  float(score),   # cosine similarity in [0, 1]
            })
        return hits

    def count(self) -> int:
        return self.index.ntotal


# ------------------------------------------------------------------ #
# Quick smoke-test                                                    #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    from ingestion import load_and_chunk_directory

    store = FAISSStore()
    print(f"Existing vectors in FAISS: {store.count()}")

    if store.count() == 0:
        chunks = load_and_chunk_directory("sample_docs")
        store.add_chunks(chunks)

    print("\n--- FAISS test query ---")
    results = store.query("What is retrieval-augmented generation?", top_k=2)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] source={r['source']}  similarity={r['score']:.4f}")
        print(r["text"][:250], "...")
