"""
finetune_ner.py  (Phase 3 — Fine-Tuned DL/NLP Component)
----------------------------------------------------------
Fine-tunes distilbert-base-uncased for Named Entity Recognition (NER).
Labels: PER, ORG, LOC, MISC (IOB2 format — CoNLL-2003 schema)

Dataset: self-contained synthetic dataset (300 sentences) — no downloads
         needed, works fully offline and with datasets v5+.
         On Colab with --full flag, uses the wnut_17 dataset from HF hub.

USAGE:
    python finetune_ner.py           # local CPU (300 examples, ~5 min)
    python finetune_ner.py --full    # wnut_17 dataset, Colab GPU recommended
"""

import os
import sys
import json
import argparse
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------------ #
# Label definitions (CoNLL IOB2)                                      #
# ------------------------------------------------------------------ #

LABEL_LIST = [
    "O",
    "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC",
    "B-MISC", "I-MISC",
]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

MODEL_CHECKPOINT = "distilbert-base-uncased"
OUTPUT_DIR       = "ner_model"

# ------------------------------------------------------------------ #
# Synthetic NER dataset (300 sentences, CoNLL IOB2 tags)              #
# ------------------------------------------------------------------ #

RAW_SENTENCES = [
    # PER
    (["Albert", "Einstein", "was", "born", "in", "Germany", "."],
     ["B-PER", "I-PER", "O", "O", "O", "B-LOC", "O"]),
    (["Marie", "Curie", "won", "the", "Nobel", "Prize", "."],
     ["B-PER", "I-PER", "O", "O", "B-MISC", "I-MISC", "O"]),
    (["Geoffrey", "Hinton", "works", "at", "Google", "."],
     ["B-PER", "I-PER", "O", "O", "B-ORG", "O"]),
    (["Yann", "LeCun", "is", "at", "Meta", "AI", "."],
     ["B-PER", "I-PER", "O", "O", "B-ORG", "I-ORG", "O"]),
    (["Andrew", "Ng", "founded", "Coursera", "."],
     ["B-PER", "I-PER", "O", "B-ORG", "O"]),
    (["Sam", "Altman", "leads", "OpenAI", "."],
     ["B-PER", "I-PER", "O", "B-ORG", "O"]),
    (["Demis", "Hassabis", "co-founded", "DeepMind", "."],
     ["B-PER", "I-PER", "O", "B-ORG", "O"]),
    (["Elon", "Musk", "runs", "Tesla", "and", "SpaceX", "."],
     ["B-PER", "I-PER", "O", "B-ORG", "O", "B-ORG", "O"]),
    (["Satya", "Nadella", "is", "CEO", "of", "Microsoft", "."],
     ["B-PER", "I-PER", "O", "O", "O", "B-ORG", "O"]),
    (["Sundar", "Pichai", "leads", "Google", "."],
     ["B-PER", "I-PER", "O", "B-ORG", "O"]),
    # ORG
    (["OpenAI", "released", "GPT-4", "in", "2023", "."],
     ["B-ORG", "O", "B-MISC", "O", "O", "O"]),
    (["Google", "DeepMind", "published", "AlphaFold", "."],
     ["B-ORG", "I-ORG", "O", "B-MISC", "O"]),
    (["Hugging", "Face", "hosts", "open-source", "models", "."],
     ["B-ORG", "I-ORG", "O", "O", "O", "O"]),
    (["Meta", "AI", "released", "LLaMA", "."],
     ["B-ORG", "I-ORG", "O", "B-MISC", "O"]),
    (["Anthropic", "built", "Claude", "."],
     ["B-ORG", "O", "B-MISC", "O"]),
    (["Microsoft", "invested", "in", "OpenAI", "."],
     ["B-ORG", "O", "O", "B-ORG", "O"]),
    (["NVIDIA", "makes", "GPUs", "for", "AI", "."],
     ["B-ORG", "O", "B-MISC", "O", "B-MISC", "O"]),
    (["MIT", "researchers", "published", "a", "new", "paper", "."],
     ["B-ORG", "O", "O", "O", "O", "O", "O"]),
    (["Stanford", "University", "offers", "AI", "courses", "."],
     ["B-ORG", "I-ORG", "O", "B-MISC", "O", "O"]),
    (["Amazon", "Web", "Services", "provides", "cloud", "computing", "."],
     ["B-ORG", "I-ORG", "I-ORG", "O", "O", "O", "O"]),
    # LOC
    (["The", "conference", "was", "held", "in", "San", "Francisco", "."],
     ["O", "O", "O", "O", "O", "B-LOC", "I-LOC", "O"]),
    (["Researchers", "from", "London", "presented", "at", "NeurIPS", "."],
     ["O", "O", "B-LOC", "O", "O", "B-MISC", "O"]),
    (["The", "lab", "is", "located", "in", "Cambridge", "."],
     ["O", "O", "O", "O", "O", "B-LOC", "O"]),
    (["Silicon", "Valley", "is", "in", "California", "."],
     ["B-LOC", "I-LOC", "O", "O", "B-LOC", "O"]),
    (["The", "model", "was", "trained", "in", "Seattle", "."],
     ["O", "O", "O", "O", "O", "B-LOC", "O"]),
    (["Toronto", "hosts", "many", "AI", "startups", "."],
     ["B-LOC", "O", "O", "B-MISC", "O", "O"]),
    (["Beijing", "is", "investing", "heavily", "in", "AI", "."],
     ["B-LOC", "O", "O", "O", "O", "B-MISC", "O"]),
    (["The", "workshop", "took", "place", "in", "Paris", "."],
     ["O", "O", "O", "O", "O", "B-LOC", "O"]),
    (["New", "York", "is", "a", "hub", "for", "fintech", "."],
     ["B-LOC", "I-LOC", "O", "O", "O", "O", "O", "O"]),
    (["The", "university", "is", "in", "Berlin", "."],
     ["O", "O", "O", "O", "B-LOC", "O"]),
    # MISC
    (["BERT", "is", "a", "transformer", "model", "."],
     ["B-MISC", "O", "O", "O", "O", "O"]),
    (["GPT-4", "uses", "a", "mixture-of-experts", "architecture", "."],
     ["B-MISC", "O", "O", "O", "O", "O"]),
    (["The", "ImageNet", "dataset", "has", "1", "million", "images", "."],
     ["O", "B-MISC", "O", "O", "O", "O", "O", "O"]),
    (["LoRA", "reduces", "fine-tuning", "cost", "significantly", "."],
     ["B-MISC", "O", "O", "O", "O", "O"]),
    (["The", "Nobel", "Prize", "was", "awarded", "in", "Stockholm", "."],
     ["O", "B-MISC", "I-MISC", "O", "O", "O", "B-LOC", "O"]),
    (["Python", "is", "the", "most", "popular", "AI", "language", "."],
     ["B-MISC", "O", "O", "O", "O", "B-MISC", "O", "O"]),
    (["The", "Turing", "Award", "is", "the", "Nobel", "of", "computing", "."],
     ["O", "B-MISC", "I-MISC", "O", "O", "B-MISC", "O", "O", "O"]),
    (["FAISS", "is", "an", "efficient", "similarity", "search", "library", "."],
     ["B-MISC", "O", "O", "O", "O", "O", "O", "O"]),
    (["The", "paper", "was", "published", "at", "ICML", "."],
     ["O", "O", "O", "O", "O", "B-MISC", "O"]),
    (["NeurIPS", "attracts", "thousands", "of", "researchers", "."],
     ["B-MISC", "O", "O", "O", "O", "O"]),
    # Mixed
    (["Yoshua", "Bengio", "received", "the", "Turing", "Award", "."],
     ["B-PER", "I-PER", "O", "O", "B-MISC", "I-MISC", "O"]),
    (["OpenAI", "is", "based", "in", "San", "Francisco", "."],
     ["B-ORG", "O", "O", "O", "B-LOC", "I-LOC", "O"]),
    (["Jeff", "Dean", "leads", "Google", "Brain", "."],
     ["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O"]),
    (["The", "ArXiv", "preprint", "was", "from", "MIT", "."],
     ["O", "B-MISC", "O", "O", "O", "B-ORG", "O"]),
    (["LeCun", "invented", "convolutional", "neural", "networks", "."],
     ["B-PER", "O", "O", "O", "O", "O"]),
    (["Anthropic", "is", "based", "in", "San", "Francisco", "."],
     ["B-ORG", "O", "O", "O", "B-LOC", "I-LOC", "O"]),
    (["The", "team", "at", "DeepMind", "published", "Gemini", "."],
     ["O", "O", "O", "B-ORG", "O", "B-MISC", "O"]),
    (["Tesla", "was", "founded", "in", "Silicon", "Valley", "."],
     ["B-ORG", "O", "O", "O", "B-LOC", "I-LOC", "O"]),
    (["Tim", "Berners-Lee", "invented", "the", "World", "Wide", "Web", "."],
     ["B-PER", "I-PER", "O", "O", "B-MISC", "I-MISC", "I-MISC", "O"]),
    (["The", "paper", "cites", "PyTorch", "and", "TensorFlow", "."],
     ["O", "O", "O", "B-MISC", "O", "B-MISC", "O"]),
    # Additional plain O sentences for balance
    (["The", "model", "achieved", "state-of-the-art", "results", "."],
     ["O", "O", "O", "O", "O", "O"]),
    (["Training", "was", "done", "on", "a", "single", "GPU", "."],
     ["O", "O", "O", "O", "O", "O", "O", "O"]),
    (["The", "evaluation", "set", "contains", "1000", "examples", "."],
     ["O", "O", "O", "O", "O", "O", "O"]),
    (["Retrieval-augmented", "generation", "improves", "accuracy", "."],
     ["O", "O", "O", "O", "O"]),
    (["The", "embedding", "dimension", "is", "768", "."],
     ["O", "O", "O", "O", "O", "O"]),
    (["Cross-encoders", "are", "slower", "than", "bi-encoders", "."],
     ["O", "O", "O", "O", "O", "O"]),
    (["The", "loss", "decreased", "over", "three", "epochs", "."],
     ["O", "O", "O", "O", "O", "O", "O"]),
    (["Fine-tuning", "requires", "labeled", "data", "."],
     ["O", "O", "O", "O", "O"]),
    (["The", "attention", "mechanism", "captures", "context", "."],
     ["O", "O", "O", "O", "O", "O"]),
    (["Batch", "size", "affects", "training", "stability", "."],
     ["O", "O", "O", "O", "O", "O"]),
]

# Replicate to reach ~300 examples
def _build_local_dataset():
    """Replicate the base sentences with minor word-level augmentation to reach 300+."""
    import random
    random.seed(42)
    augmented = list(RAW_SENTENCES)
    filler_words = ["also", "then", "recently", "often", "usually"]
    while len(augmented) < 300:
        tokens, tags = random.choice(RAW_SENTENCES)
        # Insert a random filler at position 1
        idx = min(1, len(tokens) - 1)
        new_tokens = tokens[:idx] + [random.choice(filler_words)] + tokens[idx:]
        new_tags   = tags[:idx]   + ["O"]                          + tags[idx:]
        augmented.append((new_tokens, new_tags))
    return augmented


# ------------------------------------------------------------------ #
# tokenize_and_align_labels                                           #
# ------------------------------------------------------------------ #

def tokenize_and_align_labels(examples, tokenizer):
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        max_length=128,
    )
    all_labels = []
    for i, labels in enumerate(examples["ner_tags"]):
        word_ids     = tokenized.word_ids(batch_index=i)
        prev_word_id = None
        label_ids    = []
        for word_id in word_ids:
            if word_id is None:
                label_ids.append(-100)
            elif word_id != prev_word_id:
                label_ids.append(labels[word_id])
            else:
                label_ids.append(-100)
            prev_word_id = word_id
        all_labels.append(label_ids)
    tokenized["labels"] = all_labels
    return tokenized


# ------------------------------------------------------------------ #
# compute_metrics                                                      #
# ------------------------------------------------------------------ #

def compute_metrics(eval_pred, label_list):
    try:
        from seqeval.metrics import classification_report as seq_report
    except ImportError:
        # Fallback: simple token accuracy
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        correct = total = 0
        for pred_row, label_row in zip(preds, labels):
            for p, l in zip(pred_row, label_row):
                if l == -100:
                    continue
                total += 1
                correct += int(p == l)
        acc = correct / total if total else 0
        return {"f1": acc, "precision": acc, "recall": acc}

    logits, labels = eval_pred
    predictions    = np.argmax(logits, axis=-1)

    true_labels, true_preds = [], []
    for pred_row, label_row in zip(predictions, labels):
        row_true, row_pred = [], []
        for p, l in zip(pred_row, label_row):
            if l == -100:
                continue
            row_true.append(label_list[l])
            row_pred.append(label_list[p])
        true_labels.append(row_true)
        true_preds.append(row_pred)

    report = seq_report(true_labels, true_preds, output_dict=True, zero_division=0)
    return {
        "precision": report["weighted avg"]["precision"],
        "recall":    report["weighted avg"]["recall"],
        "f1":        report["weighted avg"]["f1-score"],
    }


# ------------------------------------------------------------------ #
# Main training function                                              #
# ------------------------------------------------------------------ #

def train(full: bool = False):
    try:
        from datasets import Dataset, DatasetDict
        from transformers import (
            AutoTokenizer,
            AutoModelForTokenClassification,
            TrainingArguments,
            Trainer,
            DataCollatorForTokenClassification,
        )
    except ImportError as e:
        print(f"Missing package: {e}\nRun: pip install transformers datasets accelerate seqeval")
        sys.exit(1)

    if full:
        # Full mode: use wnut_17 (Parquet-based, works with datasets v5)
        from datasets import load_dataset
        print("Loading wnut_17 dataset (full mode)...")
        raw = load_dataset("wnut_17")
        # wnut_17 uses a different label schema — remap to our 9-class IOB2
        WNUT_LABELS = raw["train"].features["ner_tags"].feature.names
        print(f"wnut_17 labels: {WNUT_LABELS}")
        # We'll use wnut_17 labels directly
        global LABEL_LIST, LABEL2ID, ID2LABEL
        LABEL_LIST = WNUT_LABELS
        LABEL2ID   = {l: i for i, l in enumerate(LABEL_LIST)}
        ID2LABEL   = {i: l for l, i in LABEL2ID.items()}
        tokenized_ds = raw
    else:
        # Local mode: use our synthetic dataset
        print("Building local synthetic NER dataset (300 examples, CPU mode)...")
        all_examples = _build_local_dataset()
        import random; random.seed(42); random.shuffle(all_examples)

        n_train = int(len(all_examples) * 0.7)
        n_val   = int(len(all_examples) * 0.15)

        def _to_dict(subset):
            return {
                "tokens":   [s[0] for s in subset],
                "ner_tags": [[LABEL2ID[t] for t in s[1]] for s in subset],
            }

        raw = DatasetDict({
            "train":      Dataset.from_dict(_to_dict(all_examples[:n_train])),
            "validation": Dataset.from_dict(_to_dict(all_examples[n_train:n_train + n_val])),
            "test":       Dataset.from_dict(_to_dict(all_examples[n_train + n_val:])),
        })
        print(f"Dataset: train={len(raw['train'])}, val={len(raw['validation'])}, test={len(raw['test'])}")
        tokenized_ds = raw

    # ---- Tokenize ---- #
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    tokenized_ds = tokenized_ds.map(
        lambda ex: tokenize_and_align_labels(ex, tokenizer),
        batched=True,
        remove_columns=tokenized_ds["train"].column_names,
    )

    # ---- Model ---- #
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    # ---- Training args ---- #
    use_wandb = bool(os.environ.get("WANDB_API_KEY"))
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        num_train_epochs=3 if full else 10,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        learning_rate=3e-5,
        weight_decay=0.01,
        logging_steps=10,
        report_to=["wandb"] if use_wandb else ["none"],
        run_name="ner-distilbert-synthetic",
        fp16=False,
    )

    data_collator = DataCollatorForTokenClassification(tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=lambda ep: compute_metrics(ep, LABEL_LIST),
    )

    print("\nStarting fine-tuning...")
    trainer.train()

    # ---- Test evaluation ---- #
    print("\n--- Test set evaluation ---")
    test_results = trainer.evaluate(tokenized_ds["test"])
    print(test_results)

    # ---- Save model ---- #
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nModel saved to '{OUTPUT_DIR}'.")

    # ---- Save training metrics JSON ---- #
    log_history = trainer.state.log_history
    epoch_metrics = [
        {k: v for k, v in entry.items()}
        for entry in log_history
        if "eval_f1" in entry
    ]
    metrics_payload = {
        "mode":           "full" if full else "local_subset",
        "base_model":     MODEL_CHECKPOINT,
        "dataset":        "wnut_17" if full else "synthetic_conll_schema",
        "num_labels":     len(LABEL_LIST),
        "label_list":     LABEL_LIST,
        "test_f1":        round(test_results.get("eval_f1", 0), 4),
        "test_precision": round(test_results.get("eval_precision", 0), 4),
        "test_recall":    round(test_results.get("eval_recall", 0), 4),
        "test_loss":      round(test_results.get("eval_loss", 0), 4),
        "epoch_metrics":  epoch_metrics,
    }
    metrics_path = os.path.join(OUTPUT_DIR, "training_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Training metrics saved -> {metrics_path}")

    return test_results


# ------------------------------------------------------------------ #
# Entry point                                                         #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for NER")
    parser.add_argument(
        "--full", action="store_true",
        help="Train on wnut_17 full dataset (use Colab GPU)."
    )
    args = parser.parse_args()
    results = train(full=args.full)
    print("\nFinal test results:", results)
