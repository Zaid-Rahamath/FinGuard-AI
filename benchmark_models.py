"""
Compares models on the two jobs that make the checker slow: splitting an answer into claims, and verifying a claim.

    python benchmark_models.py

For each model it makes 2 calls of each kind with the SAME prompts the real pipeline uses, and reports how long
they take and whether the output was usable and correct. Takes a few minutes (the big model is slow, which is the point).
Needs your NVIDIA key.
"""
import json
import time

from extract_claims import build_prompt as extraction_prompt, parse_claims, SYSTEM as EXTRACT_SYSTEM
from llm import ask
from verify_claims import SYSTEM as VERIFY_SYSTEM, build_prompt as verification_prompt, parse_verdict

MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b",       # what the project uses now
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "poolside/laguna-xs-2.1",
    "nvidia/nemotron-3.5-bolt-e4b",
]
TRIALS = 2

ANSWER = ("NVIDIA's Data Center revenue was $79.0 billion in the second quarter of fiscal year 2027, up 71% from a year ago. "
          "NVIDIA repurchased 49 million shares for $19.7 billion. NVIDIA also announced a 10-for-1 stock split.")
PASSAGES = [
    "Data Center revenue was $89.0 billion, up 117% from a year ago and up 18% sequentially, driven by the ramp of our "
    "Blackwell Ultra infrastructure.",
    "In the second quarter and first half of fiscal year 2027, we repurchased 94 million and 203 million shares of our "
    "common stock for $19.7 billion and $39.8 billion, respectively.",
    "Edge Computing revenue was $7.2 billion, up 27% from a year ago and up 13% sequentially.",
]
# claims with a known right answer
CHECKS = [
    ("NVIDIA's Data Center revenue was $79.0 billion in the second quarter of fiscal year 2027.", "contradicted"),
    ("NVIDIA repurchased 94 million shares for $19.7 billion in the second quarter of fiscal year 2027.", "supported"),
]

print(f"{'model':<44}{'split: s':>9}{'ok':>5}{'verify: s':>11}{'right':>7}")
for model in MODELS:
    split_times, split_ok, ver_times, ver_right = [], 0, [], 0
    for _ in range(TRIALS):
        t = time.time()
        try:
            text, _m = ask(extraction_prompt("q", ANSWER, "NVIDIA"), system=EXTRACT_SYSTEM, temperature=0, models=[model])
            claims = parse_claims(text)
            split_ok += 1 if len(claims) >= 3 else 0
        except Exception:
            pass
        split_times.append(time.time() - t)
    for claim, gold in CHECKS:
        t = time.time()
        try:
            text, _m = ask(verification_prompt(claim, PASSAGES), system=VERIFY_SYSTEM, temperature=0, models=[model])
            ver_right += 1 if parse_verdict(text)["verdict"] == gold else 0
        except Exception:
            pass
        ver_times.append(time.time() - t)
    avg = lambda xs: sum(xs) / len(xs)
    print(f"{model:<44}{avg(split_times):>9.1f}{f'{split_ok}/{TRIALS}':>5}{avg(ver_times):>11.1f}{f'{ver_right}/{len(CHECKS)}':>7}", flush=True)

print("\nsplit ok = the model returned a usable list of 3 or more claims; right = the verdict matched the known answer.")
