"""
Stage 6: correction and re-verification.

    python correct_responses.py

Takes the responses that Stage 5 flagged (UNRELIABLE / PARTLY UNSUPPORTED / NEEDS REVIEW) and,
claim by claim:
  - supported claim     -> kept as it is
  - contradicted claim  -> rewritten by the LLM using ONLY the evidence sentence from the report
                           (or "cannot fix" if the evidence doesn't address the claim)
  - not_found claim     -> removed (we have nothing true to replace it with)
Every rewritten claim is then sent back through the same verifier (Stage 4). A correction only counts
if it comes back SUPPORTED with no automatic-check flags; otherwise it is marked NEEDS REVIEW and is
left out of the corrected answer.

The corrected answer is the verified claims joined together. It reads a bit choppy on purpose:
no extra LLM writing means no new chance to hallucinate.

Needs your NVIDIA key. Reads data/scores.json, writes data/corrected.json.
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor

from llm import ask
from retrieval import Index
from extract_claims import numbers_in
from verify_claims import FILING, TOP_K, WIDE_K, check_verdict, verify

TO_FIX = ("UNRELIABLE", "PARTLY UNSUPPORTED", "NEEDS REVIEW")
SYSTEM = "You correct factual claims using only the evidence you are given."


def build_fix_prompt(claim, evidence, question=""):
    return (
        "Fix the CLAIM so that it agrees with the EVIDENCE.\n\n"
        "Rules:\n"
        "- Use ONLY the evidence. Never add a fact that is not in the evidence.\n"
        "- Replace whatever is wrong with what the evidence says. If the claim contains details the "
        "evidence does not cover (such as \"globally\" or \"full-time\"), DROP those details instead of keeping them.\n"
        "- If the claim denies something (\"there is no X\") and the evidence shows X exists, state what the evidence says.\n"
        "- Write one sentence. It may say something different from the original claim; that is expected.\n"
        "- Output CANNOT_FIX only if the evidence is about a completely different topic than the claim.\n"
        "- Output only the corrected sentence (or CANNOT_FIX).\n\n"
        "Examples (a different company):\n"
        "CLAIM: Globex revenue grew 12%.\n"
        "EVIDENCE: Total revenue was $2.0 billion, up 9% year over year.\n"
        "OUTPUT: Globex revenue grew 9% year over year.\n\n"
        "CLAIM: There are no regulatory matters involving Globex.\n"
        "EVIDENCE: In May the company received a subpoena from a regulator about its pricing.\n"
        "OUTPUT: In May Globex received a subpoena from a regulator about its pricing.\n\n"
        "CLAIM: As of the second quarter, Globex employs 9,000 full-time workers worldwide.\n"
        "EVIDENCE: The company employed approximately 14,200 people at quarter end.\n"
        "OUTPUT: Globex employed approximately 14,200 people at quarter end.\n\n"
        "CLAIM: Globex's CEO is Jane Doe.\n"
        "EVIDENCE: Gross margin was 40%, compared with 38% in the prior year quarter.\n"
        "OUTPUT: CANNOT_FIX\n\n"
        "Now your turn.\n"
        + (f"QUESTION THE ANSWER WAS RESPONDING TO: {question}\n" if question else "")
        + f"CLAIM: {claim}\nEVIDENCE: {evidence}\nOUTPUT:"
    )


def fix_claim(claim, evidence, question=""):
    """Returns (corrected sentence or None, note). The note says why a fix failed."""
    try:
        text, model = ask(build_fix_prompt(claim, evidence, question), system=SYSTEM, temperature=0)
    except RuntimeError as e:
        return None, f"the model call failed: {str(e)[:120]}"
    lines = [ln.strip().strip('"').strip() for ln in text.strip().splitlines() if ln.strip()]
    lines = [ln for ln in lines if not ln.endswith(":")]          # skip "Here is the corrected sentence:"
    if not lines:
        return None, f"empty reply from {model}"
    if "CANNOT_FIX" in " ".join(lines).upper():
        return None, f"{model} said CANNOT_FIX; its reply: {text.strip()[:150]!r}"
    return lines[0], model


def recheck(index, claim):
    """Same two-step check as Stage 4: 3 passages first, 6 if the first look says not_found."""
    hits = index.search(claim, k=TOP_K)
    passages = [c.text for _, c in hits]
    result, _ = verify(claim, passages)
    if result["verdict"] == "not_found":
        wide = [c.text for _, c in index.search(claim, k=WIDE_K)]
        if wide != passages:
            passages = wide
            result, _ = verify(claim, passages)
    return result, check_verdict(claim, result, passages)


_STOP = {"a", "an", "the", "of", "in", "to", "at", "and", "was", "were", "is", "are", "for", "from", "by",
         "on", "as", "during", "acme", "corp", "company", "its", "has", "had", "with"}


def _content(text):
    words = {w.strip(".,") for w in re.findall(r"[a-z0-9$%][a-z0-9,.$%]*", text.lower())}
    return words - _STOP - {""}


def drop_redundant(claims):
    """Drops a claim whose content is (almost) fully contained in a fuller claim, so answers don't repeat themselves."""
    keep = []
    for i, a in enumerate(claims):
        ca = _content(a)
        redundant = False
        for j, b in enumerate(claims):
            cb = _content(b)
            if i == j or not (len(cb) > len(ca) or (len(cb) == len(ca) and j < i)):
                continue
            if ca and len(ca & cb) / len(ca) >= 0.85 and numbers_in(a) <= numbers_in(b):
                redundant = True
                break
        if not redundant:
            keep.append(a)
    return keep


def sentence(text):
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else text + "."


def _handle_claim(index, question, c):
    """What to do with one claim. Returns (action, text to put in the corrected answer or None)."""
    v = c["verdict"]
    if v == "supported" and not c["flags"]:
        return {"action": "kept", "claim": c["claim"]}, c["claim"]
    if v == "contradicted":
        fixed, note = fix_claim(c["claim"], c["evidence"], question) if c["evidence"] else (None, "no evidence sentence")
        if fixed is None:
            return {"action": "removed", "claim": c["claim"], "why": f"contradicted, could not be fixed: {note}"}, None
        try:
            result, flags = recheck(index, fixed)
        except RuntimeError:
            result, flags = {"verdict": "error", "evidence": "", "reason": ""}, []
        ok = result["verdict"] == "supported" and not flags
        action = {"action": "corrected" if ok else "needs_review", "claim": c["claim"], "new_claim": fixed,
                  "recheck_verdict": result["verdict"], "recheck_evidence": result["evidence"], "flags": flags}
        return action, (fixed if ok else None)
    if v == "not_found":
        return {"action": "removed", "claim": c["claim"], "why": "not found in the report"}, None
    return {"action": "needs_review", "claim": c["claim"], "why": "could not be checked cleanly"}, None  # error, or flagged


def correct_response(index, resp, workers=6):
    """Claims are handled in parallel (each wrong claim needs a rewrite and a re-check, which is slow one by one)."""
    claims = resp["claims"]
    if workers > 1 and len(claims) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda c: _handle_claim(index, resp["question"], c), claims))   # keeps the order
    else:
        results = [_handle_claim(index, resp["question"], c) for c in claims]
    actions = [a for a, _ in results]
    final = [t for _, t in results if t]

    kept_final = drop_redundant(final)
    for text in final:
        if text not in kept_final:
            actions.append({"action": "merged", "claim": text})
    final = kept_final

    review = any(a["action"] == "needs_review" for a in actions)
    if not final:
        status = "NEEDS REVIEW (nothing verified)" if review else "NOTHING LEFT TO SAY"
    elif review:
        status = "PARTIAL (some claims need review)"
    else:
        status = "CORRECTED"
    return actions, " ".join(sentence(x) for x in final), status


def main():
    scores = json.load(open("data/scores.json", encoding="utf-8"))
    index = Index.from_file(FILING)
    targets = [r for r in scores if r["label"] in TO_FIX]
    print(f"{len(targets)} responses to correct\n")

    out, tally = [], {"kept": 0, "corrected": 0, "removed": 0, "needs_review": 0, "merged": 0}
    for n, r in enumerate(targets, 1):
        actions, corrected, status = correct_response(index, r)
        out.append({"question": r["question"], "mode": r["mode"], "original_answer": r["answer"],
                    "label": r["label"], "score": r["score"], "actions": actions,
                    "corrected_answer": corrected, "status": status})
        print(f"=== [{n}/{len(targets)}] ({r['mode']}) {r['question']}   [{r['label']} {r['score']}]")
        for a in actions:
            tally[a["action"]] += 1
            if a["action"] == "kept":
                print(f"  kept        {a['claim']}")
            elif a["action"] == "removed":
                print(f"  REMOVED     {a['claim']}   ({a['why']})")
            elif a["action"] == "merged":
                print(f"  merged      {a['claim']}   (repeats a fuller claim, left out of the final answer)")
            else:
                tag = "CORRECTED  " if a["action"] == "corrected" else "NEEDS REVIEW"
                print(f"  {tag} was: {a['claim']}")
                if "new_claim" in a:
                    print(f"              now: {a['new_claim']}")
                    print(f"              re-check: {a['recheck_verdict'].upper()}" +
                          (f"  !! {', '.join(a['flags'])}" if a["flags"] else ""))
        print(f"  --> {status}")
        print(f"  CORRECTED ANSWER: {corrected or '(nothing)'}\n", flush=True)

    with open("data/corrected.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    tried = tally["corrected"] + tally["needs_review"]
    print("=== SUMMARY")
    print(f"  claims kept: {tally['kept']} | corrected and verified: {tally['corrected']} | "
          f"removed: {tally['removed']} | needs review: {tally['needs_review']} | merged duplicates: {tally['merged']}")
    print(f"  statuses: " + ", ".join(f"{s}: {sum(1 for o in out if o['status'] == s)}"
                                      for s in sorted({o['status'] for o in out})))
    print("\nSaved to data/corrected.json")


if __name__ == "__main__":
    main()
