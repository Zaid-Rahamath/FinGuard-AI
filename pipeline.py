"""
The whole checker as one function, used by the demo page (app.py) and usable from your own code.

    from pipeline import load_index, check_answer
    index = load_index("data/real_10q.htm")
    result = check_answer(index, "What was Data Center revenue?", "Data Center revenue was $79 billion.", "NVIDIA")
    print(result["label"], result["score"], result["corrected_answer"])

What check_answer does:
  1. splits the answer into single-fact claims            (extract_claims.py)
  2. drops statements about the model's own knowledge     (verify_claims.DROP)
  3. checks every claim against the filing, several at a time   (retrieval + verifier, with a wider second look)
  4. scores each claim and the whole answer               (score_responses.py)
  5. rewrites wrong claims from the evidence, re-checks   (correct_responses.py, also several at a time)
Everything is returned as one dictionary (also easy to save as JSON).
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import llm as _llm
from correct_responses import correct_response
from extract_claims import extract
from retrieval import Index
from score_responses import score_response, verdict_confidence
from verify_claims import DROP, TOP_K, WIDE_K, check_verdict, verify

_search_lock = threading.Lock()   # the embedding model is not guaranteed thread-safe, so searches take turns


def load_index(path):
    return Index.from_file(path)


def _search(index, text, k):
    with _search_lock:
        return index.search(text, k=k)


def check_claim(index, claim):
    """Verdict + evidence + confidence for one claim."""
    hits = _search(index, claim, TOP_K)
    passages = [c.text for _, c in hits]
    result, _ = verify(claim, passages)
    first_verdict, second_look = None, False
    if result["verdict"] == "not_found":                       # maybe the search just missed it: look wider
        first_verdict, second_look = "not_found", True
        wide = _search(index, claim, WIDE_K)
        wide_passages = [c.text for _, c in wide]
        if wide_passages != passages:
            hits, passages = wide, wide_passages
            result, _ = verify(claim, passages)
    flags = check_verdict(claim, result, passages)
    rec = {"claim": claim, "verdict": result["verdict"], "evidence": result["evidence"], "reason": result["reason"],
           "flags": flags, "second_look": second_look, "first_verdict": first_verdict,
           "retrieved": [{"score": round(s, 3), "text": c.text} for s, c in hits]}
    rec["confidence"] = verdict_confidence(rec)
    return rec


def _calls():
    return getattr(_llm, "stats", lambda: (0, 0.0))()[0]


def check_answer(index, question, answer, company="the company", workers=6, progress=None):
    """progress(done, total, message) is called as claims finish (used for the progress bar).
    The result includes "timing": seconds and number of model calls for each stage."""
    started = time.time()
    say = progress or (lambda done, total, msg: None)
    timing = {}

    def stage(name, t0, c0):
        timing[name] = {"seconds": round(time.time() - t0, 1), "calls": _calls() - c0}

    say(0, 1, "Splitting the answer into claims...")
    t0, c0 = time.time(), _calls()
    try:
        claims, _ = extract(question, answer, company)
    except RuntimeError as e:
        return {"error": f"Could not split the answer into claims: {e}", "seconds": round(time.time() - started, 1)}
    stage("split", t0, c0)

    to_check = [c for c in claims if not DROP.search(c)]
    dropped = [c for c in claims if DROP.search(c)]

    t0, c0 = time.time(), _calls()
    checked = {}
    if to_check:
        say(0, len(to_check), f"Checking {len(to_check)} claims against the filing...")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(check_claim, index, c): c for c in to_check}
            for n, fut in enumerate(as_completed(futures), 1):
                c = futures[fut]
                try:
                    checked[c] = fut.result()
                except RuntimeError as e:
                    checked[c] = {"claim": c, "verdict": "error", "evidence": "", "reason": str(e)[:150], "flags": [],
                                  "second_look": False, "first_verdict": None, "retrieved": [], "confidence": 0.05}
                say(n, len(to_check), f"Checked {n} of {len(to_check)} claims")
    ordered = [checked[c] for c in to_check]              # keep the order of the original answer
    stage("check", t0, c0)

    score, label = score_response(ordered)
    t0, c0 = time.time(), _calls()
    corrected_answer, status, actions = "", "", []
    if label in ("UNRELIABLE", "PARTLY UNSUPPORTED", "NEEDS REVIEW"):
        say(len(to_check), len(to_check), "Correcting the wrong claims from the evidence...")
        actions, corrected_answer, status = correct_response(index, {"question": question, "claims": ordered},
                                                            workers=workers)
    stage("correct", t0, c0)
    return {"question": question, "answer": answer, "label": label, "score": score, "claims": ordered,
            "dropped": dropped, "corrected_answer": corrected_answer, "correction_status": status,
            "actions": actions, "timing": timing, "seconds": round(time.time() - started, 1)}
