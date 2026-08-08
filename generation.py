"""
generation.py  (updated — Phase 5: streaming support)
------------------------------------------------------
Adds a `stream_answer()` generator so the Streamlit UI can display
tokens as they arrive (write_stream), giving a much better UX.
The original `generate_answer()` is kept intact for backward compatibility.
"""

import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

MODEL_NAME = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """You are a helpful research assistant. Answer the user's \
question using ONLY the context provided below. If the answer cannot be \
found in the context, say "I don't have enough information in the \
provided documents to answer that." Do not use outside knowledge. \
Always mention which source(s) you used in your answer."""


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    """
    Assemble the retrieved chunks into a numbered context block and pair
    it with the question. Numbering + source labels make it easy for
    the model (and for us) to trace an answer back to its source.
    """
    context_blocks = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(f"[Source {i}: {chunk['source']}]\n{chunk['text']}")
    context = "\n\n".join(context_blocks)

    prompt = f"""Context:
{context}

Question: {question}

Answer the question using only the context above, and cite the source number(s) you used, e.g. (Source 1)."""
    return prompt


def generate_answer(question: str, retrieved_chunks: list[dict],
                    system_prompt: str = SYSTEM_PROMPT) -> str:
    """Send the assembled prompt to the LLM and return its full answer."""
    if not retrieved_chunks:
        return "I don't have enough information in the provided documents to answer that."

    user_prompt = build_prompt(question, retrieved_chunks)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=600,
    )
    return response.choices[0].message.content


def stream_answer(question: str, retrieved_chunks: list[dict],
                  system_prompt: str = SYSTEM_PROMPT):
    """
    Generator that yields text tokens one by one as the LLM produces them.
    Use with Streamlit's st.write_stream() for real-time display.

    Phase 5 feature: streaming responses improve perceived latency because
    the user sees output immediately instead of waiting for the full reply.
    """
    if not retrieved_chunks:
        yield "I don't have enough information in the provided documents to answer that."
        return

    user_prompt = build_prompt(question, retrieved_chunks)

    stream = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=600,
        stream=True,   # <-- key flag for streaming
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


if __name__ == "__main__":
    # Quick manual test using fake retrieved chunks (no vector DB needed)
    fake_chunks = [
        {
            "source": "ml_basics.txt",
            "text": "Retrieval-Augmented Generation, or RAG, is a technique that "
                    "combines a retrieval system with a generative language model. "
                    "It reduces hallucination by grounding answers in retrieved text.",
        }
    ]
    print("--- Non-streaming ---")
    answer = generate_answer("What is RAG and why is it useful?", fake_chunks)
    print(answer)

    print("\n--- Streaming ---")
    for token in stream_answer("What is RAG and why is it useful?", fake_chunks):
        print(token, end="", flush=True)
    print()