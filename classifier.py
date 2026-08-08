# -*- coding: utf-8 -*-
"""
classifier.py  (Phase 2 — Classical ML Query Router)
-----------------------------------------------------
Job: train (or load) a scikit-learn query classifier that routes each user
question to the correct pipeline:

  factual_lookup   → standard RAG (retrieve + generate)
  summarization    → map-reduce summarisation over full doc
  analytical       → RAG + multi-step reasoning prompt
  out_of_scope     → polite fallback, no LLM call needed

WHY CLASSICAL ML HERE (instead of just prompting the LLM):
  - Zero latency: sklearn inference is microseconds, no API round-trip
  - Zero cost: no tokens used for routing
  - Explainable: you can inspect feature importances
  - Robust: a prompt-based router can itself be manipulated / confused

DESIGN:
  Features:  TF-IDF character/word n-grams (sparse, fast, surprisingly good
             for short query classification)
  Pipeline:  TfidfVectorizer → LogisticRegression (primary)
             Also trains Random Forest + SVM for the comparison table
  Labels:    ~200 synthetic + curated examples generated below

The classifier is saved with joblib so the app never re-trains at runtime.
"""

import os
import json
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix

# ------------------------------------------------------------------ #
# Paths                                                               #
# ------------------------------------------------------------------ #

MODEL_DIR           = "classifier_model"
MODEL_PATH          = os.path.join(MODEL_DIR, "query_classifier.joblib")
LABEL_MAP_PATH      = os.path.join(MODEL_DIR, "label_map.json")
COMPARISON_PATH     = os.path.join(MODEL_DIR, "comparison_results.json")

LABELS = ["factual_lookup", "summarization", "analytical", "out_of_scope"]

# ------------------------------------------------------------------ #
# Training data (synthetic + curated)                                 #
# 50 examples per class — enough for a strong demo                   #
# ------------------------------------------------------------------ #

TRAINING_DATA = {
    "factual_lookup": [
        "What is RAG?",
        "Who invented the transformer architecture?",
        "What year was BERT released?",
        "Define attention mechanism.",
        "What is a vector embedding?",
        "What does LLM stand for?",
        "What is the purpose of ChromaDB?",
        "What is FAISS used for?",
        "When was GPT-4 released?",
        "What is LoRA in the context of fine-tuning?",
        "What is a cross-encoder?",
        "How many layers does BERT have?",
        "What is cosine similarity?",
        "What is the softmax function?",
        "What is perplexity in language models?",
        "What is tokenisation?",
        "What is a prompt template?",
        "Define retrieval-augmented generation.",
        "What is the difference between FAISS and ChromaDB?",
        "What is sentence-transformers?",
        "What is Groq?",
        "What is Hugging Face?",
        "What does fine-tuning mean?",
        "What is a knowledge base?",
        "What is scikit-learn?",
        "What is the all-MiniLM-L6-v2 model?",
        "How does nearest neighbour search work?",
        "What is an embedding dimension?",
        "What is a bi-encoder?",
        "What is context window?",
        "What is hallucination in LLMs?",
        "What is the temperature parameter?",
        "What does top-k retrieval mean?",
        "What is a chunk in document processing?",
        "What is overlap in chunking?",
        "What is PEFT?",
        "What is Llama 3?",
        "What is distilBERT?",
        "What is named entity recognition?",
        "What is F1 score?",
        "What is precision and recall?",
        "What is TF-IDF?",
        "What is a confusion matrix?",
        "What is logistic regression?",
        "What is a random forest?",
        "What is an SVM?",
        "What is gradient descent?",
        "What is overfitting?",
        "What is a loss function?",
        "What is backpropagation?",
    ],
    "summarization": [
        "Summarize this document.",
        "Give me a summary of the uploaded files.",
        "What is this paper about?",
        "Provide a brief overview of the content.",
        "Can you summarize the key points?",
        "Give me a tldr of this document.",
        "What are the main ideas in this text?",
        "Summarise the findings in the research paper.",
        "Condense this report into a few sentences.",
        "What is the abstract of this paper?",
        "Summarize the methodology section.",
        "Give me the executive summary.",
        "What does this article cover?",
        "Briefly describe the contents of the document.",
        "What are the conclusions of the study?",
        "Can you distil the key takeaways?",
        "Provide a high-level summary.",
        "Outline the main topics covered.",
        "What is the gist of the document?",
        "Summarize in bullet points.",
        "What does the introduction say?",
        "Give an overview of the uploaded PDFs.",
        "What is the document primarily about?",
        "Explain the contents of this file briefly.",
        "Synthesise the information in the document.",
        "Summarize all the papers I uploaded.",
        "What topics are covered across the documents?",
        "Create a summary of the entire knowledge base.",
        "What themes appear throughout the documents?",
        "Condense the uploaded research into one paragraph.",
        "Summarize the results section.",
        "Give a brief description of the study.",
        "What are the major findings?",
        "Sum up what this text says.",
        "What is covered in the document set?",
        "Provide an overview of the literature.",
        "What is the document about in simple terms?",
        "Can you explain what these papers say?",
        "Give a summary of each document.",
        "What information is in the knowledge base?",
        "Summarize the key arguments made.",
        "What points does the author make?",
        "Summarize the technical content.",
        "What is the purpose of this document?",
        "What are the main contributions?",
        "Summarize the background section.",
        "Give me a recap of the paper.",
        "What does the discussion section conclude?",
        "Provide a digest of the uploaded content.",
        "What is the overall message?",
    ],
    "analytical": [
        "Compare FAISS and ChromaDB for production use.",
        "What are the trade-offs between chunking strategies?",
        "Which retrieval method is better for long documents?",
        "Analyse the advantages of RAG over pure fine-tuning.",
        "Compare logistic regression and SVM on this task.",
        "What are the pros and cons of using Groq vs Ollama?",
        "How does re-ranking improve retrieval quality?",
        "Why is LoRA more efficient than full fine-tuning?",
        "Compare bi-encoder and cross-encoder approaches.",
        "What factors affect chunking strategy choice?",
        "Evaluate the trade-offs of different embedding models.",
        "Why would you choose FAISS over ChromaDB?",
        "How does overlap in chunking affect answer quality?",
        "Analyse the effect of temperature on LLM output.",
        "What are the implications of using a small chunk size?",
        "Compare the models by F1 score and explain the differences.",
        "Why does re-ranking add latency and is it worth it?",
        "Discuss the trade-offs between retrieval and generation.",
        "How do different classifiers compare on this dataset?",
        "What are the strengths and weaknesses of TF-IDF features?",
        "Analyse why context precision matters in RAG.",
        "How does embedding dimension affect retrieval accuracy?",
        "Compare GPT-4 and Llama 3 for document QA tasks.",
        "What are the failure modes of RAG systems?",
        "Explain when RAG fails and what alternatives exist.",
        "Compare ANN index types (flat, IVF, HNSW).",
        "Why is faithfulness an important RAG metric?",
        "How does chunk size affect the quality of retrieved context?",
        "Analyse the impact of the system prompt on answer accuracy.",
        "What are the computational trade-offs of cross-encoders?",
        "Compare DistilBERT and BERT for NER tasks.",
        "Why is precision more important than recall in this context?",
        "What are the advantages of sentence embeddings over TF-IDF?",
        "How does the choice of vector database affect scalability?",
        "Discuss the trade-offs of few-shot vs zero-shot prompting.",
        "Analyse the effect of overlap on retrieval coverage.",
        "Compare synchronous vs streaming LLM responses in the UI.",
        "What are the risks of using an LLM without retrieval grounding?",
        "How do different chunking strategies compare empirically?",
        "Analyse the classification results from the comparison table.",
        "What are the key design decisions in building a RAG system?",
        "Compare entity recognition approaches for document tagging.",
        "How would you scale this system to handle 1 million documents?",
        "What are the ethical considerations of this system?",
        "Analyse the retrieval quality improvements from re-ranking.",
        "Compare Hugging Face Spaces vs AWS for deployment.",
        "What are the bottlenecks in the current pipeline?",
        "How does the query classifier reduce API costs?",
        "Analyse what happens when retrieved context is irrelevant.",
        "Compare cold-start vs warm-start embedding model loading.",
    ],
    "out_of_scope": [
        "What is the weather today?",
        "Tell me a joke.",
        "Who won the cricket match yesterday?",
        "What should I have for dinner?",
        "Can you write me a poem?",
        "What is the stock price of Apple?",
        "Book a flight to London.",
        "What movies are popular right now?",
        "Generate an image of a cat.",
        "Play some music.",
        "What is the latest news?",
        "Help me write a cover letter.",
        "What is the GDP of India?",
        "Translate this to French.",
        "What is 2+2?",
        "Who is the president of the USA?",
        "Set a timer for 10 minutes.",
        "What is the capital of Japan?",
        "Write a Python function to sort a list.",
        "Explain quantum physics.",
        "What are the best restaurants nearby?",
        "How do I cook pasta?",
        "What is Bitcoin trading at?",
        "Who won the Oscar for best picture?",
        "Can you help me write an email?",
        "What is the population of China?",
        "Tell me about history of the Roman Empire.",
        "What are some good TV shows?",
        "How do I lose weight?",
        "What is the meaning of life?",
        "Can you recommend a book to read?",
        "What is the weather in New York?",
        "How do I invest in stocks?",
        "Explain the French revolution.",
        "What are the rules of chess?",
        "How do I fix my car?",
        "What is the best programming language?",
        "Who invented the internet?",
        "What are the planets in the solar system?",
        "How old is the universe?",
        "What is cryptocurrency?",
        "Can you write a speech for me?",
        "What is the speed of light?",
        "How do I make coffee?",
        "What are the symptoms of flu?",
        "Can you solve this math problem?",
        "Who is Elon Musk?",
        "What is meditation?",
        "How do I learn guitar?",
        "What are some travel tips?",
    ],
}


def build_dataset():
    """Flatten the dict into (text, label) pairs."""
    texts, labels = [], []
    for label, examples in TRAINING_DATA.items():
        for text in examples:
            texts.append(text)
            labels.append(label)
    return texts, labels


def train_and_evaluate():
    """Train LR, RF, SVM; print comparison table; save best model."""
    texts, labels = build_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # ---- Feature extractor (shared across all classifiers) ---- #
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),   # unigrams + bigrams
        min_df=1,
        sublinear_tf=True,    # log(1+tf) damping — helps on short texts
        analyzer="word",
    )

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM (RBF kernel)":    CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, random_state=42), ensemble=False),
    }

    print("\n" + "=" * 60)
    print("QUERY CLASSIFIER — MODEL COMPARISON")
    print("=" * 60)

    results = {}
    for name, clf in classifiers.items():
        pipe = Pipeline([("tfidf", tfidf), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        cv_scores = cross_val_score(pipe, texts, labels, cv=5, scoring="f1_macro")

        report = classification_report(y_test, y_pred, target_names=LABELS, output_dict=True)
        macro_f1 = report["macro avg"]["f1-score"]
        accuracy  = report["accuracy"]

        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred, target_names=LABELS))
        print(f"5-fold CV macro-F1: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

        results[name] = {
            "accuracy":  accuracy,
            "macro_f1":  macro_f1,
            "cv_mean":   cv_scores.mean(),
            "cv_std":    cv_scores.std(),
            "pipeline":  pipe,
        }

    # ---- Pick best by CV macro-F1 ---- #
    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    best_pipe  = results[best_name]["pipeline"]

    print("\n" + "=" * 60)
    print(f"BEST MODEL: {best_name}  (CV macro-F1 = {results[best_name]['cv_mean']:.3f})")
    print("=" * 60)

    # ---- Comparison table (for the report) ---- #
    print("\n| Model               | Accuracy | Macro F1 | 5-fold CV F1        |")
    print("|---------------------|----------|----------|---------------------|")
    for name, r in results.items():
        print(f"| {name:<19} | {r['accuracy']:.3f}    | {r['macro_f1']:.3f}    | {r['cv_mean']:.3f} +/- {r['cv_std']:.3f} |")

    # ---- Save best model ---- #
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)
    with open(LABEL_MAP_PATH, "w") as f:
        json.dump({"labels": LABELS, "best_model": best_name}, f, indent=2)
    print(f"\nSaved best model -> {MODEL_PATH}")

    # ---- Persist comparison table as JSON (for the UI) ---- #
    comparison_json = []
    for name, r in results.items():
        # Get per-class F1 from the test set
        pipe = r["pipeline"]
        y_pred_all = pipe.predict(X_test)
        report = classification_report(y_test, y_pred_all, target_names=LABELS, output_dict=True)
        per_class = {
            label: round(report[label]["f1-score"], 4)
            for label in LABELS
            if label in report
        }
        comparison_json.append({
            "model":       name,
            "accuracy":    round(r["accuracy"], 4),
            "macro_f1":    round(r["macro_f1"], 4),
            "cv_mean":     round(r["cv_mean"], 4),
            "cv_std":      round(r["cv_std"], 4),
            "is_best":     name == best_name,
            "per_class_f1": per_class,
        })
    with open(COMPARISON_PATH, "w") as f:
        json.dump({"results": comparison_json, "best_model": best_name, "labels": LABELS}, f, indent=2)
    print(f"Comparison table saved -> {COMPARISON_PATH}")

    return best_pipe


# ------------------------------------------------------------------ #
# Inference interface used by the pipeline                            #
# ------------------------------------------------------------------ #

class QueryClassifier:
    """Load (or train) the saved classifier and route queries."""

    def __init__(self):
        if os.path.exists(MODEL_PATH):
            self.pipeline = joblib.load(MODEL_PATH)
            print("Query classifier loaded from disk.")
        else:
            print("No saved classifier found — training now...")
            self.pipeline = train_and_evaluate()

    def classify(self, query: str) -> dict:
        """
        Returns:
            {
              "label": str,           # e.g. "factual_lookup"
              "confidence": float,    # probability of predicted class
              "all_scores": dict,     # {label: prob} for all classes
            }
        """
        probs  = self.pipeline.predict_proba([query])[0]
        classes = self.pipeline.classes_
        label   = classes[np.argmax(probs)]
        conf    = float(np.max(probs))
        all_scores = {c: round(float(p), 4) for c, p in zip(classes, probs)}

        return {"label": label, "confidence": conf, "all_scores": all_scores}


if __name__ == "__main__":
    # Re-train and evaluate when run directly
    train_and_evaluate()

    clf = QueryClassifier()
    test_queries = [
        "What is RAG?",
        "Summarize all the documents.",
        "Compare FAISS and ChromaDB.",
        "What is the weather today?",
    ]
    print("\n--- Live classification demo ---")
    for q in test_queries:
        result = clf.classify(q)
        print(f"\nQuery : {q!r}")
        print(f"Label : {result['label']}  (confidence={result['confidence']:.2%})")
        print(f"Scores: {result['all_scores']}")
