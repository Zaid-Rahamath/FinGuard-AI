"""
Tests NVIDIA free-endpoint models by keyword against the live model list.

    python test_nvidia.py

Needs the NVIDIA_API_KEY environment variable (you set it in the terminal).
"""
import os
import re
import sys
import time

from openai import OpenAI

key = os.environ.get("NVIDIA_API_KEY")
if not key:
    sys.exit("NVIDIA_API_KEY is not set in this window. Run the $env:NVIDIA_API_KEY=... command again.")

client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=key, timeout=30, max_retries=0)

try:
    names = sorted(m.id for m in client.models.list().data)
except Exception as e:
    sys.exit(f"Could not list models: {str(e)[:200]}")
print(f"NVIDIA lists {len(names)} models\n")


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


# chat-type models from the build.nvidia.com Free Endpoint page, fastest/smallest first
WANTED = [
    "bolt-e4b", "lightning-30b", "muse-glimmer", "laguna", "riva-translate-4b",
    "deepseek-v4", "minimax-m3", "glm-5", "mistral-large-4", "step-5",
    "kimi-k3", "super-vl-120b", "nemotron-3-ultra",
]

picked = []
for w in WANTED:
    hit = next((n for n in names if norm(w) in norm(n)), None)
    if hit and hit not in picked:
        picked.append(hit)
    elif not hit:
        print(f"(not in your API list: {w})")
print()

working = []
for model in picked:
    print(f"trying {model} ...", flush=True)
    t = time.time()
    try:
        reply = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly one word: working"}],
            max_tokens=60,
            temperature=0,
        )
        text = (reply.choices[0].message.content or "").strip()
        print(f"OK    {model}  ({time.time() - t:.1f}s)  ->  {text!r}")
        working.append((time.time() - t, model))
    except Exception as e:
        print(f"FAIL  {model}  ({time.time() - t:.1f}s)  ->  {str(e)[:100]}")

print()
if working:
    print("Working models, fastest first:")
    for secs, m in sorted(working):
        print(f"  {secs:5.1f}s  {m}")
else:
    print("Working models: none (paste this whole output to me)")
