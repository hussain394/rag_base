"""
ab_testing.py  (Bonus — A/B Testing Framework)
------------------------------------------------
Job: compare two pipeline configurations (prompt templates OR chunking
strategies) side-by-side using the Phase 4 eval set, and produce a
statistical comparison table.

WHY A/B TESTING:
  "I tried two chunk sizes and the bigger one felt better" is not
  convincing. "I ran both on 25 labelled examples and the 400-word
  chunks improved context_recall by 12% with p<0.05" is. This module
  turns informal experimentation into a proper engineering discipline.

Configurations you can compare:
  - chunk_size=200 vs chunk_size=400
  - overlap=0 vs overlap=50
  - Prompt template A (concise) vs Prompt template B (step-by-step)
  - re-ranking on vs off (already in eval_pipeline.py)
"""

import json
import os
import sys
import numpy as np
from scipy import stats as scipy_stats

# Ensure parent dir on path when run as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

EVAL_SET_PATH = os.path.join(os.path.dirname(__file__), "eval", "eval_set.json")
AB_RESULTS_PATH = os.path.join(os.path.dirname(__file__), "eval", "ab_results.json")

# ------------------------------------------------------------------ #
# Prompt templates to compare                                         #
# ------------------------------------------------------------------ #

PROMPT_A = """Context:
{context}

Question: {question}

Answer the question using only the context above, and cite the source number(s) you used, e.g. (Source 1)."""

PROMPT_B = """Context:
{context}

Question: {question}

Think step-by-step:
1. Identify the most relevant facts from the context.
2. Reason carefully to form your answer.
3. State your answer clearly and cite which source(s) (e.g., Source 1) support it.

Answer:"""


# ------------------------------------------------------------------ #
# Per-item metric helper                                              #
# ------------------------------------------------------------------ #

def _cos_sim(a, b):
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(a, b))


def _score_item(question, ground_truth, answer, chunks, embedder):
    """Return a dict of metric scores for one QA item."""
    if not answer or not chunks:
        return None

    context = " ".join(c.get("text", "") for c in chunks)
    q_emb   = embedder.encode(question)
    gt_emb  = embedder.encode(ground_truth)
    ans_emb = embedder.encode(answer)
    ctx_emb = embedder.encode(context)

    chunk_embs = embedder.encode([c.get("text", "") for c in chunks])

    precision_hits = sum(
        1 for ce in chunk_embs if _cos_sim(ce, gt_emb) >= 0.45
    )

    return {
        "faithfulness":      _cos_sim(ans_emb, ctx_emb),
        "answer_relevance":  _cos_sim(ans_emb, q_emb),
        "context_precision": precision_hits / len(chunks) if chunks else 0,
        "context_recall":    _cos_sim(ctx_emb, gt_emb),
    }


# ------------------------------------------------------------------ #
# Run one config                                                      #
# ------------------------------------------------------------------ #

def run_config(pipeline, prompt_template: str, config_name: str,
               embedder, eval_set: list) -> dict:
    """
    Evaluate pipeline using a specific prompt template.
    Returns per-item scores and summary stats.
    """
    from generation import SYSTEM_PROMPT

    # Temporarily monkey-patch build_prompt in generation module
    import generation as gen_module

    original_build = gen_module.build_prompt

    def patched_build(question, retrieved_chunks):
        context_blocks = []
        for i, c in enumerate(retrieved_chunks, start=1):
            context_blocks.append(f"[Source {i}: {c['source']}]\n{c['text']}")
        context = "\n\n".join(context_blocks)
        return prompt_template.format(context=context, question=question)

    gen_module.build_prompt = patched_build

    items = []
    for item in eval_set:
        q  = item["question"]
        gt = item["ground_truth"]
        try:
            result = pipeline.ask(q)
        except Exception as e:
            print(f"  Error on '{q[:40]}': {e}")
            continue

        if result.get("query_label") == "out_of_scope":
            continue

        scores = _score_item(q, gt, result.get("answer", ""),
                             result.get("sources", []), embedder)
        if scores:
            items.append(scores)

    gen_module.build_prompt = original_build   # restore

    if not items:
        return {"config": config_name, "n": 0}

    summary = {"config": config_name, "n": len(items)}
    for key in ["faithfulness", "answer_relevance", "context_precision", "context_recall"]:
        vals = [x[key] for x in items]
        summary[key] = {"mean": round(np.mean(vals), 4), "std": round(np.std(vals), 4)}
        summary[f"_raw_{key}"] = vals

    return summary


# ------------------------------------------------------------------ #
# Statistical comparison                                              #
# ------------------------------------------------------------------ #

def compare(result_a: dict, result_b: dict):
    """
    Run a Wilcoxon signed-rank test on each metric between A and B.
    Prints a results table with significance stars.
    """
    metrics = ["faithfulness", "answer_relevance", "context_precision", "context_recall"]

    print("\n" + "=" * 75)
    print(f"A/B COMPARISON:  [{result_a['config']}]  vs  [{result_b['config']}]")
    print("=" * 75)
    print(f"{'Metric':<22} {'A mean':>8} {'B mean':>8} {'Diff':>8} {'p-value':>10}  Sig?")
    print("-" * 75)

    comparison = {}
    for metric in metrics:
        if metric not in result_a or metric not in result_b:
            continue

        a_vals = result_a.get(f"_raw_{metric}", [])
        b_vals = result_b.get(f"_raw_{metric}", [])

        a_mean = result_a[metric]["mean"]
        b_mean = result_b[metric]["mean"]
        diff   = b_mean - a_mean

        # Wilcoxon signed-rank test (non-parametric, good for small n)
        if len(a_vals) >= 5 and len(b_vals) >= 5:
            n = min(len(a_vals), len(b_vals))
            try:
                _, pval = scipy_stats.wilcoxon(a_vals[:n], b_vals[:n])
            except Exception:
                pval = 1.0
        else:
            pval = 1.0

        sig = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
        winner = "B" if diff > 0 else "A" if diff < 0 else "="

        print(f"{metric:<22} {a_mean:>8.4f} {b_mean:>8.4f} {diff:>+8.4f} {pval:>10.4f}  {sig} ({winner})")
        comparison[metric] = {"a": a_mean, "b": b_mean, "diff": diff, "p": pval, "sig": sig}

    print("-" * 75)
    print("Significance: *** p<0.01  ** p<0.05  * p<0.10\n")
    return comparison


# ------------------------------------------------------------------ #
# Main                                                                #
# ------------------------------------------------------------------ #

def run_ab_test():
    from sentence_transformers import SentenceTransformer
    from rag_pipeline import RAGPipeline

    print("Loading eval set...")
    with open(EVAL_SET_PATH) as f:
        eval_set = json.load(f)

    print("Loading embedder...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print("Loading pipeline...")
    pipeline = RAGPipeline(use_reranker=True)

    if pipeline.store.count() == 0:
        print("ERROR: No documents ingested. Run the app first and ingest sample_docs.")
        return

    print("\nRunning Config A (standard prompt)...")
    result_a = run_config(pipeline, PROMPT_A, "Standard prompt", embedder, eval_set)

    print("\nRunning Config B (chain-of-thought prompt)...")
    result_b = run_config(pipeline, PROMPT_B, "Chain-of-thought prompt", embedder, eval_set)

    comparison = compare(result_a, result_b)

    # Save results (strip raw arrays for JSON)
    save_a = {k: v for k, v in result_a.items() if not k.startswith("_raw_")}
    save_b = {k: v for k, v in result_b.items() if not k.startswith("_raw_")}
    output = {"config_a": save_a, "config_b": save_b, "comparison": comparison}

    os.makedirs("eval", exist_ok=True)
    with open(AB_RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"A/B results saved to {AB_RESULTS_PATH}")
    return output


if __name__ == "__main__":
    run_ab_test()
