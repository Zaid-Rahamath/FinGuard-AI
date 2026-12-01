"""
Measures how often the right passage shows up in the top results.

    python eval_retrieval.py

For each question in data/retrieval_questions.json, we check whether one of the
top-k retrieved chunks contains the known answer text.
"""
import json

from retrieval import Index

FILING = "data/sample_filing.txt"
QUESTIONS = "data/retrieval_questions.json"

index = Index.from_file(FILING)
questions = json.load(open(QUESTIONS))
print(f"backend: {index.name} | {len(index.chunks)} chunks | {len(questions)} questions\n")

ranks = []
for q in questions:
    results = index.search(q["question"], k=5)
    rank = next((i + 1 for i, (_, c) in enumerate(results)
                 if q["answer_contains"].lower() in c.text.lower()), None)
    ranks.append(rank)
    print(f"{'OK  ' if rank else 'MISS'} rank={rank}  {q['question']}")

n = len(ranks)
for k in (1, 3, 5):
    hits = sum(1 for r in ranks if r and r <= k)
    print(f"\nhit@{k}: {hits}/{n} = {hits / n:.0%}", end="")
print()
