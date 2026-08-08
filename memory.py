"""
memory.py  (Bonus — Conversation Memory / Multi-turn Chat)
----------------------------------------------------------
Job: maintain a rolling conversation history so the LLM sees previous
turns when generating the next answer — enabling follow-up questions
like "Who wrote it?" after asking "What is RAG?".

HOW IT WORKS:
  We keep the last N (question, answer) pairs in a list and prepend them
  to the user prompt as a "Conversation history" block. The LLM then
  has the context to resolve pronouns and follow-ups.

  We cap history at MAX_TURNS pairs to avoid the LLM's context window
  filling up — in production you'd use a summarisation step instead
  (map-reduce or a dedicated "memory compression" LLM call).

WHY THIS MATTERS (interview):
  Stateless RAG answers each question in isolation. Conversation memory
  turns it into a real assistant that can handle multi-step research
  workflows: "Summarize the paper" → "What are its limitations?" →
  "Compare those to the approach in document 2."
"""

from dataclasses import dataclass, field
from typing import Optional

MAX_TURNS = 5   # keep the last 5 Q&A pairs in context


@dataclass
class ConversationTurn:
    question: str
    answer:   str


@dataclass
class ConversationMemory:
    """Simple rolling window of Q&A turns."""
    turns: list[ConversationTurn] = field(default_factory=list)

    def add(self, question: str, answer: str):
        self.turns.append(ConversationTurn(question=question, answer=answer))
        # Keep only the last MAX_TURNS turns
        if len(self.turns) > MAX_TURNS:
            self.turns = self.turns[-MAX_TURNS:]

    def clear(self):
        self.turns = []

    def is_empty(self) -> bool:
        return len(self.turns) == 0

    def to_prompt_block(self) -> str:
        """
        Format history as a readable block to prepend to the user prompt.
        Example output:
            Conversation history:
            User: What is RAG?
            Assistant: RAG stands for ...

            User: Why is it better than fine-tuning?
            Assistant: RAG is better because ...
        """
        if self.is_empty():
            return ""

        lines = ["Conversation history:"]
        for turn in self.turns:
            lines.append(f"User: {turn.question}")
            # Truncate very long answers to avoid prompt bloat
            answer_excerpt = turn.answer[:300] + "..." if len(turn.answer) > 300 else turn.answer
            lines.append(f"Assistant: {answer_excerpt}")
            lines.append("")   # blank line between turns

        return "\n".join(lines)

    def augment_question(self, question: str) -> str:
        """
        Prepend conversation history to the current question so the
        retrieval embedding is more contextual for follow-up questions.

        E.g., if history ends with "What is FAISS?" and the new question
        is "How does it compare to ChromaDB?", the augmented query is:
        "How does it compare to ChromaDB? [context: FAISS]"
        — which retrieves better chunks.
        """
        if self.is_empty():
            return question

        # Use the last question as context hint for embedding
        last_q = self.turns[-1].question
        return f"{question} [context: {last_q[:80]}]"

    def __len__(self):
        return len(self.turns)


def build_memory_prompt(question: str, retrieved_chunks: list[dict],
                        memory: Optional[ConversationMemory] = None) -> str:
    """
    Build a prompt that includes both conversation history AND retrieved context.
    This is the core of multi-turn RAG.
    """
    # Retrieved context block
    context_blocks = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(f"[Source {i}: {chunk['source']}]\n{chunk['text']}")
    context = "\n\n".join(context_blocks)

    # History block (empty string if no memory)
    history_block = memory.to_prompt_block() if memory and not memory.is_empty() else ""

    prompt_parts = []
    if history_block:
        prompt_parts.append(history_block)
    prompt_parts.append(f"Context from documents:\n{context}")
    prompt_parts.append(
        f"Question: {question}\n\n"
        "Answer the question using only the document context above, "
        "taking the conversation history into account. "
        "Cite the source number(s) you used, e.g. (Source 1)."
    )

    return "\n\n".join(prompt_parts)
