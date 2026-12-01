"""
Stage 4: verification.

    python verify_claims.py

For every claim from Stage 3:
  1. Drop "fictional company / no real data" statements (they are comments about the
     model's own knowledge, not facts about the company). Dropped claims are listed, not lost.
  2. Retrieve the best passages from the filing (Stage 1 search).
  3. Ask the LLM for a verdict: supported / contradicted / not_found, with the exact
     sentence it relied on.
  4. If the verdict is "not_found", take a second look with a wider search (more passages),
     because the first search may simply have missed the right sentence.
  5. Run automatic checks on the verdict (was the quote really in the passages? do the
     numbers in a "supported" claim appear in its evidence?).

Results go to data/verdicts.json after every claim, so if the script stops you can
just run it again and it continues where it left off.
"""
import json
import os
import re
from collections import Counter

from extract_claims import numbers_in
from llm import ask
from retrieval import Index

FILING = "data/sample_filing.txt"
IN_FILE = "data/claims.json"
OUT_FILE = "data/verdicts.json"
TOP_K = 3      # passages for the first look
WIDE_K = 6     # passages for the second look at "not_found" claims

# statements about the model's own knowledge ("Acme is fictional", "no real results exist")
DROP = re.compile(
    r"\bfictional\b|\bplaceholder\b|\bnot a real\b|\bno (?:real|actual)\b|\bany (?:real|actual)\b"
    r"|\bdoes not (?:publish|file|have actual)\b"
    # statements about the model's own knowledge or the calendar, not about the filing
    r"|\bknowledge cutoff\b|\btraining data\b|\b(?:has|have) not yet occurred\b|\bnot yet occurred\b"
    r"|\bspeculative\b|\bmost recent(?:ly)? reported\b"
    r"|\bas of (?:early |late |mid-?)?(?:[a-z]+ )?20\d\d,.*\b(?:not (?:yet )?(?:available|occurred|reported)|unavailable|(?:are|is) available)\b"
    # statements about the prompt ("the excerpts do not contain..."), not about the filing
    r"|\bexcerpts?\b|\bprovided (?:text|context|passages?)\b",
    re.I,
)

SYSTEM = "You are a careful fact-checker. You judge claims only against the passages you are given. You output only valid JSON."
VERDICTS = {"supported", "contradicted", "not_found"}


def build_prompt(claim, passages):
    numbered = "\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return (
        f"CLAIM: {claim}\n\nPASSAGES:\n{numbered}\n\n"
        "Decide whether the passages support the claim.\n\n"
        "Verdicts:\n"
        '- "supported": a passage states the claim or clearly implies it.\n'
        '- "contradicted": a passage states something that conflicts with the claim '
        "(a different number, the opposite direction, or a denial).\n"
        '- "not_found": the passages say nothing about the claim. Missing information is NOT a contradiction.\n\n'
        "Rules:\n"
        "- Use ONLY the passages. Ignore anything you know from elsewhere.\n"
        "- Numbers, percentages, dates and names must match exactly. Different numbers means contradicted.\n"
        '- "evidence" must be ONE sentence copied word for word from a passage ("" if not_found).\n'
        '- "reason" is one short sentence.\n'
        'Output ONLY JSON: {"verdict": "...", "evidence": "...", "reason": "..."}'
    )


def parse_verdict(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in reply")
    data = json.loads(text[start:end + 1])
    verdict = str(data.get("verdict", "")).strip().lower().replace(" ", "_")
    if verdict not in VERDICTS:
        raise ValueError(f"bad verdict: {verdict!r}")
    return {"verdict": verdict, "evidence": str(data.get("evidence", "")).strip(),
            "reason": str(data.get("reason", "")).strip()}


def verify(claim, passages):
    last = None
    for _ in range(2):
        text, model = ask(build_prompt(claim, passages), system=SYSTEM, temperature=0)
        try:
            return parse_verdict(text), model
        except (ValueError, json.JSONDecodeError) as e:
            last = e
    raise RuntimeError(f"could not parse verdict: {last}")


# ------------------------------------------------------------ automatic checks
def _norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


YEAR_LIKE = re.compile(
    r"\b(?:fiscal|FY)\s?\d{4}\b|\bQ\d\b|\b(?:19|20)\d{2}\b"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}\b",     # "July 26"
    re.I,
)


def check_verdict(claim, result, passages):
    flags = []
    ev = result["evidence"]
    if ev and _norm(ev) not in _norm(" ".join(passages)):
        flags.append("evidence not quoted exactly")
    if result["verdict"] == "supported":
        if not ev:
            flags.append("supported but no evidence")
        else:
            missing = numbers_in(YEAR_LIKE.sub("", claim)) - numbers_in(ev)
            if missing:
                flags.append(f"numbers not in evidence {sorted(missing)}")
    return flags


# ------------------------------------------------------------------------ main
def main():
    records = json.load(open(IN_FILE, encoding="utf-8"))
    index = Index.from_file(FILING)
    print(f"retrieval backend: {index.name}\n")

    done = {}
    if os.path.exists(OUT_FILE):
        prev = json.load(open(OUT_FILE, encoding="utf-8"))
        # keep earlier results, except errors and "not_found" ones that never got the wider second look
        done = {(r["question"], r["mode"], r["claim"]): r for r in prev.get("verified", [])
                if r["verdict"] != "error" and (r["verdict"] != "not_found" or r.get("second_look"))}

    verified, dropped = [], []
    todo = []
    for rec in records:
        for c in rec.get("claims", []):
            item = {"question": rec["question"], "mode": rec["mode"], "claim": c["claim"]}
            if DROP.search(c["claim"]):
                dropped.append({**item, "reason": "fictional / no-real-data statement"})
            else:
                todo.append(item)

    def save():
        with open(OUT_FILE, "w", encoding="utf-8") as f:
            json.dump({"verified": verified, "dropped": dropped}, f, indent=2, ensure_ascii=False)

    print(f"{len(todo)} claims to verify, {len(dropped)} dropped by the filter\n")
    for n, item in enumerate(todo, 1):
        key = (item["question"], item["mode"], item["claim"])
        if key in done:
            verified.append(done[key])
            continue
        hits = index.search(item["claim"], k=TOP_K)
        passages = [c.text for _, c in hits]
        second_look, first_verdict = False, None
        try:
            result, model = verify(item["claim"], passages)
            if result["verdict"] == "not_found":
                first_verdict, second_look = "not_found", True
                wide = index.search(item["claim"], k=WIDE_K)
                wide_passages = [c.text for _, c in wide]
                if wide_passages != passages:
                    hits, passages = wide, wide_passages
                    result, model = verify(item["claim"], passages)
            flags = check_verdict(item["claim"], result, passages)
            err = None
        except RuntimeError as e:
            result, model, flags, err = {"verdict": "error", "evidence": "", "reason": ""}, None, [], str(e)
        rec = {**item, **result, "flags": flags, "model": model, "error": err,
               "second_look": second_look, "first_verdict": first_verdict,
               "retrieved": [{"score": round(s, 3), "text": c.text} for s, c in hits]}
        verified.append(rec)
        save()

        tag = result["verdict"].upper()
        print(f"[{n}/{len(todo)}] {tag:<12} ({item['mode']}) {item['claim']}", flush=True)
        if result["evidence"]:
            print(f"      evidence: {result['evidence']}")
        if result["reason"]:
            print(f"      reason:   {result['reason']}")
        if second_look:
            changed = " - verdict CHANGED from not_found" if result["verdict"] != "not_found" else ""
            print(f"      (second look with {len(passages)} passages{changed})")
        if flags:
            print(f"      !! {', '.join(flags)}")
        if err:
            print(f"      ERROR: {err}")
    save()

    print("\n=== DROPPED by the filter")
    for d in dropped:
        print(f"  ({d['mode']}) {d['claim']}")

    print("\n=== SUMMARY (verdicts by answer type)")
    for mode in ("open_book", "closed_book"):
        counts = Counter(v["verdict"] for v in verified if v["mode"] == mode)
        print(f"  {mode:<12} {dict(counts)}")
    changed = [v for v in verified if v.get("second_look") and v["verdict"] != "not_found"]
    print(f"  claims changed by the wider second look: {len(changed)}")
    flagged = [v for v in verified if v["flags"]]
    print(f"  claims with automatic-check flags: {len(flagged)}")
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
