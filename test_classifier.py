from classifier import QueryClassifier

clf = QueryClassifier()
tests = [
    "What is RAG?",
    "Summarize all the documents.",
    "Compare FAISS and ChromaDB.",
    "What is the weather today?",
    "Why is LoRA better than full fine-tuning?",
    "What is the capital of France?",
    "Give me a brief overview of the uploaded files.",
]
print()
for q in tests:
    r = clf.classify(q)
    label = r["label"]
    conf  = r["confidence"]
    print(f"  [{label:<18}] conf={conf:.0%}  | {q}")
