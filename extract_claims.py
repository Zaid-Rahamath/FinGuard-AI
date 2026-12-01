"""
Stage 3: claim extraction.

    python extract_claims.py

Reads data/answers.json (from Stage 2), asks the LLM to split each answer into
small, single-fact, self-contained claims, and saves data/claims.json.

It also runs two cheap automatic checks on every claim:
  - "pronoun start": claim begins with it/they/this... (not self-contained)
  - "new number": claim contains a number that is not in the original answer
                  (the extractor made something up)
"""
import json
import re

from llm import ask

SYSTEM = "You extract factual claims from text. You output only valid JSON."


def build_prompt(question, answer, company="Acme Corp"):
    return (
        "Break the ANSWER below into atomic factual claims.\n\n"
        "Rules:\n"
        "- One fact per claim (one number, one event, or one cause).\n"
        f"- Each claim must make sense on its own: write the company's name ({company}) instead of "
        '"it", "they" or "the company", and keep the time period (e.g. "in Q3 of fiscal 2026").\n'
        "- Copy numbers, units and dates exactly as written. Never add facts that are not in the answer.\n"
        "- Skip anything that is not a factual claim: refusals, apologies, \"I don't have access\", "
        "suggestions, questions, opinions.\n"
        "- If there are no factual claims, return [].\n"
        "- Output ONLY a JSON array of strings, nothing else.\n\n"
        "Example\n"
        "ANSWER: Revenue grew 12% to $4.8B, driven by cloud services.\n"
        f'OUTPUT: ["{company}\'s revenue grew 12%.", "{company}\'s revenue was $4.8B.", '
        f'"{company}\'s revenue growth was driven by cloud services."]\n\n'
        f"QUESTION (for context only): {question}\n"
        f"ANSWER: {answer}\n"
        "OUTPUT:"
    )


def parse_claims(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        raise ValueError("no JSON array found in reply")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise ValueError("reply is not a list of strings")
    return [c.strip() for c in data if c.strip()]


def extract(question, answer, company="Acme Corp"):
    """Returns (claims, model_used). Retries once if the reply isn't valid JSON."""
    last = None
    for _ in range(2):
        text, model = ask(build_prompt(question, answer, company), system=SYSTEM, temperature=0)
        try:
            return parse_claims(text), model
        except (ValueError, json.JSONDecodeError) as e:
            last = e
    raise RuntimeError(f"could not parse claims: {last}")


# ------------------------------------------------------------ automatic checks
PRONOUN_START = re.compile(r"^(it|its|they|their|this|that|these|those)\b", re.I)
NUMBER = re.compile(r"\d[\d,]*\.?\d*")


def numbers_in(text):
    return {n.replace(",", "").rstrip(".") for n in NUMBER.findall(text)}


def check_claim(claim, answer):
    flags = []
    if PRONOUN_START.match(claim):
        flags.append("pronoun start")
    extra = numbers_in(claim) - numbers_in(answer)
    if extra:
        flags.append(f"new number {sorted(extra)}")
    return flags


# ------------------------------------------------------------------------ main
def main():
    answers = json.load(open("data/answers.json", encoding="utf-8"))
    out = []
    flagged_total = claims_total = 0

    for i, a in enumerate(answers, 1):
        if a["answer"].startswith("[ERROR]"):
            print(f"[{i}/{len(answers)}] skipped (error answer)")
            continue
        try:
            claims, model = extract(a["question"], a["answer"])
            error = None
        except RuntimeError as e:
            claims, model, error = [], None, str(e)

        checked = [{"claim": c, "flags": check_claim(c, a["answer"])} for c in claims]
        out.append({**a, "claims": checked, "extractor_model": model, "error": error})

        print(f"[{i}/{len(answers)}] {a['mode']}: {a['question']}", flush=True)
        if error:
            print(f"    ERROR: {error}")
        elif not claims:
            print("    (no factual claims)")
        for c in checked:
            claims_total += 1
            mark = "  !! " + ", ".join(c["flags"]) if c["flags"] else ""
            flagged_total += 1 if c["flags"] else 0
            print(f"    - {c['claim']}{mark}")
        print()

    with open("data/claims.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved to data/claims.json: {claims_total} claims, {flagged_total} flagged by the automatic checks")


if __name__ == "__main__":
    main()
