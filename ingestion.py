"""
ingestion.py
------------
Job: read raw documents (PDF/TXT) and split them into overlapping chunks
that are small enough to embed and retrieve accurately.

WHY CHUNKING MATTERS:
LLMs and embedding models work best on short, semantically focused text
(a paragraph, not an entire book). If we embed a whole document as one
vector, that embedding becomes a "blurry average" of everything in the
doc, and retrieval quality collapses. So we split each document into
overlapping windows of text ("chunks"), embed each chunk separately, and
retrieve only the most relevant chunks for a given question.

Overlap (e.g. 50 words between consecutive chunks) prevents an idea or
sentence from being cut in half exactly at a chunk boundary.
"""

import os
import re
from dataclasses import dataclass
from pypdf import PdfReader


@dataclass
class Chunk:
    text: str
    source: str    # filename this chunk came from
    chunk_id: int  # position of this chunk within its document


def read_pdf(filepath: str) -> str:
    """Extract raw text from a PDF file, page by page."""
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return text


def read_txt(filepath: str) -> str:
    """Read raw text from a .txt file."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def clean_text(text: str) -> str:
    """Collapse repeated whitespace/newlines left over from PDF extraction."""
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, source: str, chunk_size: int = 400, overlap: int = 50) -> list[Chunk]:
    """
    Split text into overlapping chunks measured in WORDS (a simple,
    dependency-free stand-in for token count -- good enough for this
    project; in production you'd count real LLM tokens with a tokenizer
    like tiktoken).

    chunk_size=400 words is roughly 500-550 tokens: focused enough for
    good retrieval, large enough to keep context coherent.
    overlap=50 words: each chunk repeats the tail of the previous chunk
    so an idea split across a boundary isn't lost entirely.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    chunk_id = 0
    step = chunk_size - overlap

    while start < len(words):
        end = start + chunk_size
        chunk_str = " ".join(words[start:end])
        chunks.append(Chunk(text=chunk_str, source=source, chunk_id=chunk_id))
        chunk_id += 1
        start += step

    return chunks


def load_and_chunk_directory(directory: str, chunk_size: int = 400, overlap: int = 50) -> list[Chunk]:
    """
    Walk a directory, read every .pdf/.txt file, clean it, and chunk it.
    Returns a flat list of Chunk objects across ALL documents, each
    tagged with its source filename so we can cite it at answer time.
    """
    all_chunks = []
    for filename in sorted(os.listdir(directory)):
        filepath = os.path.join(directory, filename)
        if filename.lower().endswith(".pdf"):
            raw = read_pdf(filepath)
        elif filename.lower().endswith(".txt"):
            raw = read_txt(filepath)
        else:
            continue  # skip unsupported file types

        cleaned = clean_text(raw)
        doc_chunks = chunk_text(cleaned, source=filename, chunk_size=chunk_size, overlap=overlap)
        all_chunks.extend(doc_chunks)
        print(f"  Loaded '{filename}': {len(doc_chunks)} chunks")

    return all_chunks


if __name__ == "__main__":
    chunks = load_and_chunk_directory("sample_docs")
    print(f"\nTotal chunks created: {len(chunks)}")
    if chunks:
        print("\n--- Sample chunk ---")
        print(f"Source: {chunks[0].source}, chunk_id: {chunks[0].chunk_id}")
        print(chunks[0].text[:300], "...")