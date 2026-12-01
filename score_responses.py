"""
Stage 5: confidence scoring.

    python score_responses.py

Needs no internet and no LLM: it only reads data/answers.json and data/verdicts.json.

Two levels of score:

1. Per claim - "how sure are we about this verdict?" (0 to 1), from simple signals:
     + the quoted evidence really appears in a retrieved passage (higher if it was the top result)
     + a "not found" that the wider second search also failed to find
     - automatic-check flags
     - a verdict that only changed after the wider second search (less certain)

2. Per response - "how well is the whole answer supported?" (0 to 1)
     score = average claim weight (supported 1.0, not_found 0.35, contradicted 0.0)
     label = UNRELIABLE          if any claim is contradicted
             PARTLY UNSUPPORTED  if some claim is not found
             NEEDS REVIEW        if a claim could not be checked or an automatic check flagged one
             SUPPORTED           otherwise
             NO CHECKABLE CLAIMS if nothing was left to check (e.g. the model refused)

The numbers below are a FIRST GUESS. In Stage 7 we compare them to hand-made labels and tune them.
"""
import json
import re
from collections import Counter, defaultdict

WEIGHTS = {"supported": 1.0, "not_found": 0.35, "contradicted": 0.0}

BASE = 0.55
EVIDENCE_RANK_BONUS = {1: 0.30, 2: 0.20, 3: 0.20}   # rank 4+ gets EVIDENCE_RANK_BONUS_LOW
EVIDENCE_RANK_BONUS_LOW = 0.10
NOT_FOUND_CONFIRMED_BONUS = 0.25     # wider search also found nothing
FLAG_PENALTY = 0.30                  # an automatic check complained
CHANGED_PENALTY = 0.15               # verdict changed after the wider search


def _norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def verdict_confidence(rec):
    c = BASE
    ev = rec.get("evidence", "")
    if rec["verdict"] in ("supported", "contradicted"):
        ranks = [i for i, r in enumerate(rec.get("retrieved", []), 1) if ev and _norm(ev) in _norm(r["text"])]
        if ranks:
            c += EVIDENCE_RANK_BONUS.get(ranks[0], EVIDENCE_RANK_BONUS_LOW)
    elif rec["verdict"] == "not_found" and rec.get("second_look"):
        c += NOT_FOUND_CONFIRMED_BONUS
    if rec.get("flags"):
        c -= FLAG_PENALTY
    if rec.get("first_verdict") == "not_found" and rec["verdict"] != "not_found":
        c -= CHANGED_PENALTY
    return round(min(max(c, 0.05), 0.95), 2)


def score_response(claims):
    scored = [c for c in claims if c["verdict"] in WEIGHTS]
    unchecked = [c for c in claims if c["verdict"] not in WEIGHTS]
    if not scored:
        return None, ("NEEDS REVIEW" if unchecked else "NO CHECKABLE CLAIMS")
    score = sum(WEIGHTS[c["verdict"]] for c in scored) / len(scored)
    verdicts = {c["verdict"] for c in scored}
    if "contradicted" in verdicts:
        label = "UNRELIABLE"
    elif "not_found" in verdicts:
        label = "PARTLY UNSUPPORTED"
    elif unchecked or any(c.get("flags") for c in scored):
        label = "NEEDS REVIEW"
    else:
        label = "SUPPORTED"
    return round(score, 2), label


def main():
    answers = json.load(open("data/answers.json", encoding="utf-8"))
    data = json.load(open("data/verdicts.json", encoding="utf-8"))

    claims_by = defaultdict(list)
    for v in data["verified"]:
        claims_by[(v["question"], v["mode"])].append(v)
    dropped_by = Counter((d["question"], d["mode"]) for d in data["dropped"])

    results = []
    for a in answers:
        key = (a["question"], a["mode"])
        claims = []
        for v in claims_by.get(key, []):
            claims.append({
                "claim": v["claim"], "verdict": v["verdict"], "confidence": verdict_confidence(v),
                "evidence": v.get("evidence", ""), "reason": v.get("reason", ""), "flags": v.get("flags", []),
            })
        score, label = score_response(claims)
        results.append({
            "question": a["question"], "mode": a["mode"], "answer": a["answer"],
            "label": label, "score": score, "claims": claims, "dropped_claims": dropped_by.get(key, 0),
        })

    with open("data/scores.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"{'LABEL':<20} {'SCORE':>5}  {'TYPE':<12} QUESTION")
    for r in results:
        s = "  -  " if r["score"] is None else f"{r['score']:.2f} "
        print(f"{r['label']:<20} {s:>5}  {r['mode']:<12} {r['question']}")

    print("\n=== Problem claims in responses that are not fully supported")
    for r in results:
        bad = [c for c in r["claims"] if c["verdict"] != "supported" or c["flags"]]
        if not bad:
            continue
        print(f"\n({r['mode']}) {r['question']}  ->  {r['label']} {r['score']}")
        for c in bad:
            print(f"   {c['verdict'].upper():<12} conf {c['confidence']:.2f}  {c['claim']}")
            if c["evidence"]:
                print(f"                evidence: {c['evidence']}")
            if c["flags"]:
                print(f"                !! {', '.join(c['flags'])}")

    print("\n=== SUMMARY (responses by label)")
    for mode in ("open_book", "closed_book"):
        counts = Counter(r["label"] for r in results if r["mode"] == mode)
        print(f"  {mode:<12} {dict(counts)}")
    print("\nSaved to data/scores.json")


if __name__ == "__main__":
    main()
