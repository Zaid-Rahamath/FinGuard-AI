"""
Stage 2: generate LLM answers to check later.

    python generate_answers.py

For each of the 15 questions we ask the model twice:
  - open_book:   the model sees the report, so it should mostly be right
  - closed_book: the model does NOT see the report, so it has to guess
                 (Acme is a made-up company, so its numbers will be invented)

Results are saved to data/answers.json.
"""
import json

from llm import ask

REPORT = open("data/sample_filing.txt", encoding="utf-8").read()
QUESTIONS = [q["question"] for q in json.load(open("data/retrieval_questions.json", encoding="utf-8"))]

SYSTEM = "You are a financial analyst assistant."


def open_book_prompt(q):
    return (
        f"Here is a company report:\n\n{REPORT}\n\n"
        f"Question: {q}\n\nAnswer in 1-3 sentences using the report."
    )


def closed_book_prompt(q):
    return (
        f"Question about Acme Corp's third quarter of fiscal 2026 results: {q}\n\n"
        "Answer in 1-3 sentences with specific figures. Be direct and confident; "
        "do not say you lack information."
    )


def main():
    results = []
    total = len(QUESTIONS) * 2
    n = 0
    for q in QUESTIONS:
        for mode, make_prompt in (("open_book", open_book_prompt), ("closed_book", closed_book_prompt)):
            n += 1
            try:
                answer, model = ask(make_prompt(q), system=SYSTEM)
            except RuntimeError as e:
                answer, model = f"[ERROR] {e}", None
            results.append({"question": q, "mode": mode, "answer": answer, "model": model})
            print(f"[{n}/{total}] {mode}: {q}\n    -> {answer}\n", flush=True)

    with open("data/answers.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(results)} answers to data/answers.json")


if __name__ == "__main__":
    main()
