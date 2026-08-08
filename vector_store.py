"""
vectorstore.py
--------------
Job: convert text chunks into embeddings (vectors) and store them in
ChromaDB so we can later search for the chunks most relevant to a query.

WHY EMBEDDINGS + VECTOR DB:
An embedding model converts text into a list of numbers (a vector) such
that semantically similar text ends up close together in that vector
space. "The cat sat on the mat" and "A feline rested on the rug" would
have very similar vectors even though they share almost no exact words.
This is what lets us do MEANING-based search instead of exact keyword
matching.

We use 'all-MiniLM-L6-v2' from sentence-transformers because it's:
- Free and runs fully locally (no API calls, no cost)
- Small (~80MB) and fast, even on CPU
- A strong quality/speed trade-off for a portfolio project

ChromaDB is used as the vector database because it's free, runs
embedded (no separate server to manage), persists to disk, and has a
very simple Python API -- ideal for a first RAG project. FAISS is the
lower-level alternative we could swap in to show we understand how
similarity search works under the hood (raw index, no metadata store).
"""

import chromadb
from sentence_transformers import SentenceTransformer
from ingestion import Chunk

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "documents"
DB_PATH = "chroma_db"  # folder where Chroma persists data to disk


class VectorStore:
    def __init__(self, db_path: str = DB_PATH, collection_name: str = COLLECTION_NAME):
        # Load the embedding model once (it's reused for every chunk/query)
        print(f"Loading embedding model '{EMBED_MODEL_NAME}' (first run downloads it)...")
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)

        # PersistentClient writes the DB to disk so it survives restarts,
        # unlike an in-memory client which loses everything on exit.
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunks: list[Chunk]):
        """Embed a list of chunks and insert them into the collection."""
        if not chunks:
            print("No chunks to add.")
            return

        texts = [c.text for c in chunks]
        # encode() runs the chunks through the model to get vectors.
        # This is the "expensive" step -- done once at ingestion time,
        # NOT at query time.
        embeddings = self.embedder.encode(texts, show_progress_bar=True).tolist()

        ids = [f"{c.source}-{c.chunk_id}" for c in chunks]
        metadatas = [{"source": c.source, "chunk_id": c.chunk_id} for c in chunks]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        print(f"Added {len(chunks)} chunks to the vector store.")

    def query(self, question: str, top_k: int = 4) -> list[dict]:
        """
        Embed the user's question with the SAME model used for chunks,
        then ask Chroma for the top_k closest chunks by vector distance.
        This is the core of "retrieval" in RAG.
        """
        query_embedding = self.embedder.encode([question]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
        )

        # Reshape Chroma's raw output into a clean list of dicts
        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({"text": doc, "source": meta["source"], "distance": dist})
        return hits

    def count(self) -> int:
        return self.collection.count()


if __name__ == "__main__":
    from ingestion import load_and_chunk_directory

    store = VectorStore()
    print(f"Existing chunks in store: {store.count()}")

    if store.count() == 0:
        chunks = load_and_chunk_directory("sample_docs")
        store.add_chunks(chunks)

    print("\n--- Test query ---")
    results = store.query("What is retrieval-augmented generation?", top_k=2)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] source={r['source']} distance={r['distance']:.4f}")
        print(r["text"][:250], "...")