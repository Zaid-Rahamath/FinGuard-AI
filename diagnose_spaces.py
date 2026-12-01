"""
Finds out which model drops spaces when it writes new text.

    python diagnose_spaces.py

Part A (no internet needed): scans data/answers.json for glued words and
        shows which model wrote the bad answers.
Part B (uses your NVIDIA key): asks each model to write sentences containing
        exact phrases, then checks whether any came out glued together.
"""
import json
import os
import re
import sys
import time

# ---------------------------------------------------------------- Part A
GLUE = re.compile(
    r"\b(?:does|do|did|and|the|in|of|to|a|an|is|has|have|not|actual)"
    r"(?:not|the|does|have|material|financial|specific|actual|prior|fiscal)\b",
    re.I,
)
DIGIT_GLUE = re.compile(r"\b[A-Za-z]{3,}\d{4}\b")           # fiscal2026
LONG_WORD = re.compile(r"\b[A-Za-z]{15,}\b")                 # workersglobally
OK_LONG = {"responsibilities", "representatives", "internationally", "professionals", "infrastructure"}


def suspicious(text):
    found = [m.group(0) for m in GLUE.finditer(text)]
    found += DIGIT_GLUE.findall(text)
    found += [w for w in LONG_WORD.findall(text) if w.lower() not in OK_LONG]
    return found


print("=== PART A: answers you already generated")
try:
    answers = json.load(open("data/answers.json", encoding="utf-8"))
except FileNotFoundError:
    answers = []
    print("data/answers.json not found, skipping part A")

stats = {}
for a in answers:
    bad = suspicious(a["answer"])
    s = stats.setdefault(a["model"], [0, 0])
    s[0] += 1
    s[1] += 1 if bad else 0
    if bad:
        print(f"  [{a['model']}] {a['mode']}: {bad}")
for model, (n, bad) in stats.items():
    print(f"  -> {model}: {bad} of {n} answers have glued words")

# ---------------------------------------------------------------- Part B
print("\n=== PART B: free-writing test")
from openai import OpenAI

key = os.environ.get("NVIDIA_API_KEY")
if not key:
    sys.exit("NVIDIA_API_KEY is not set in this window. Run the $env:NVIDIA_API_KEY=... command again.")
client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=key, timeout=60, max_retries=0)

PHRASES = ["does not", "and does", "fiscal 2026", "in the prior year", "a material impact",
           "actual financial", "does not have", "workers globally"]
PROMPT = (
    "Write exactly three short sentences about a fictional company's quarter. Together they must "
    "contain every one of these exact phrases, written with normal spaces: "
    + "; ".join(f'"{p}"' for p in PHRASES) + ". Output only the three sentences."
)
MODELS = [
    ("nvidia/nemotron-3-ultra-550b-a55b", 5),
    ("nvidia/nemotron-3.5-super-vl-120b-a12b", 3),
    ("nvidia/nemotron-3.5-bolt-e4b", 3),
    ("poolside/laguna-xs-2.1", 3),
]

summary = {}
for model, trials in MODELS:
    print(f"\n{model}")
    glitched = 0
    used = 0
    for i in range(trials):
        try:
            r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": PROMPT}],
                                               max_tokens=900, temperature=0.2)
            out = (r.choices[0].message.content or "").strip()
        except Exception as e:
            print(f"  trial {i + 1}: ERROR {str(e)[:80]}")
            time.sleep(2)
            continue
        time.sleep(2)
        if not out:
            print(f"  trial {i + 1}: empty reply")
            continue
        used += 1
        low = out.lower()
        glued = [p for p in PHRASES if p not in low and p.replace(" ", "") in low]
        present = [p for p in PHRASES if p in low]
        if glued:
            glitched += 1
        print(f"  trial {i + 1}: {len(present)}/{len(PHRASES)} phrases fine, glued: {glued or 'none'}")
        if suspicious(out):
            print(f"     other suspicious words: {suspicious(out)}")
    summary[model] = (glitched, used)

print("\n--- Summary: trials with glued words / trials answered")
for m, (g, u) in summary.items():
    print(f"  {g}/{u}  {m}")
