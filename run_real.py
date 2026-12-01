"""
Real-filing test: the whole pipeline on NVIDIA's 10-Q.

    python run_real.py --limit 5     # quick try on the first 5 questions
    python run_real.py               # all 20 questions

For each question the LLM answers twice:
  rag          it sees the 5 best-matching excerpts from the filing (how a real RAG system works)
  closed_book  it sees nothing, so it has to guess (the model was trained before this filing existed)
Then every answer goes through claim extraction -> verification -> scoring.

Needs data/real_10q.htm, data/nvda_questions.json and your NVIDIA key.
Saves after every answer to data/real_results.json (run again to continue).
"""
import argparse
import json
import os
import re
from collections import Counter

FILING = "data/real_10q.htm"
QUESTIONS = "data/nvda_questions.json"
OUT = "data/real_results.json"
SYSTEM = "You are a financial analyst assistant."


def rag_prompt(question, passages):
    excerpts = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return (
        "Excerpts from NVIDIA's quarterly report (Form 10-Q) for the quarter ended July 26, 2026:\n\n"
        f"{excerpts}\n\nQuestion: {question}\n\n"
        "Answer in 1-3 sentences using only the excerpts. If they do not contain the answer, say so."
    )


def closed_prompt(question):
    return (
        f"Question about NVIDIA's second quarter of fiscal year 2027 (quarter ended July 26, 2026): {question}\n\n"
        "Answer in 1-3 sentences with specific figures. Be direct and confident; do not say you lack information."
    )


def check_claim(index, claim):
    """Same two-step check as Stage 4: 3 passages first, 6 if the first look says not_found."""
    from verify_claims import TOP_K, WIDE_K, check_verdict, verify

    passages = [c.text for _, c in index.search(claim, k=TOP_K)]
    result, _ = verify(claim, passages)
    if result["verdict"] == "not_found":
        wide = [c.text for _, c in index.search(claim, k=WIDE_K)]
        if wide != passages:
            passages = wide
            result, _ = verify(claim, passages)
    return result, check_verdict(claim, result, passages)


def process(index, question, mode, passages):
    from extract_claims import extract
    from llm import ask
    from score_responses import score_response
    from verify_claims import DROP

    prompt = rag_prompt(question, passages) if mode == "rag" else closed_prompt(question)
    answer, _ = ask(prompt, system=SYSTEM)
    try:
        claims, _ = extract(question, answer, company="NVIDIA")
    except RuntimeError:
        claims = []
    checked, dropped = [], []
    for c in claims:
        if DROP.search(c):
            dropped.append(c)
            continue
        try:
            result, flags = check_claim(index, c)
        except RuntimeError as e:
            result, flags = {"verdict": "error", "evidence": "", "reason": str(e)[:100]}, []
        checked.append({"claim": c, "verdict": result["verdict"], "evidence": result["evidence"],
                        "reason": result["reason"], "flags": flags})
    score, label = score_response(checked)
    return {"answer": answer, "claims": checked, "dropped": dropped, "score": score, "label": label}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="ignore saved results and start over")
    args = ap.parse_args()

    from retrieval import Index

    questions = json.load(open(QUESTIONS, encoding="utf-8"))
    if args.limit:
        questions = questions[:args.limit]
    index = Index.from_file(FILING)
    print(f"retrieval backend: {index.name} | {len(index.chunks)} chunks | {len(questions)} questions\n")

    saved = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) and not args.fresh else []
    done = {(r["question"], r["mode"]): r for r in saved}
    norm = lambda s: re.sub(r"\s+", " ", s).lower()

    for n, q in enumerate(questions, 1):
        top5 = [c.text for _, c in index.search(q["question"], k=5)]
        hit = any(norm(q["must_contain"]) in norm(p) for p in top5)
        for mode in ("rag", "closed_book"):
            if (q["question"], mode) in done:
                continue
            rec = process(index, q["question"], mode, top5)
            rec.update({"question": q["question"], "mode": mode, "retrieval_hit": hit if mode == "rag" else None})
            saved.append(rec)
            done[(q["question"], mode)] = rec
            json.dump(saved, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

            print(f"[{n}/{len(questions)}] ({mode}) {q['question'][:62]}")
            print(f"    -> {rec['label']} {rec['score'] if rec['score'] is not None else ''}"
                  + (f" | retrieval {'HIT' if hit else 'MISS'}" if mode == "rag" else ""), flush=True)

    rows = [done[(q["question"], m)] for q in questions for m in ("rag", "closed_book") if (q["question"], m) in done]

    print("\n" + "=" * 70)
    print("ANSWER ISSUES (claims that are not 'supported')")
    for r in rows:
        bad = [c for c in r["claims"] if c["verdict"] != "supported" or c["flags"]]
        if not bad:
            continue
        print(f"\n({r['mode']}) {r['question']}  ->  {r['label']}")
        for c in bad:
            print(f"   {c['verdict'].upper():<12} {c['claim'][:110]}")
            if c["evidence"]:
                print(f"                evidence: {c['evidence'][:150]}")
            elif c["reason"]:
                print(f"                reason:   {c['reason'][:150]}")
            if c["flags"]:
                print(f"                !! {', '.join(c['flags'])}")

    print("\n" + "=" * 70)
    print("SUMMARY")
    for mode in ("rag", "closed_book"):
        rs = [r for r in rows if r["mode"] == mode]
        print(f"  {mode:<12} responses by label: {dict(Counter(r['label'] for r in rs))}")
        verdicts = Counter(c["verdict"] for r in rs for c in r["claims"])
        print(f"  {'':<12} claims by verdict:   {dict(verdicts)}")
    rag = [r for r in rows if r["mode"] == "rag"]
    if rag:
        hits = sum(1 for r in rag if r["retrieval_hit"])
        print(f"  retrieval (right passage in the top 5): {hits}/{len(rag)}")
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
