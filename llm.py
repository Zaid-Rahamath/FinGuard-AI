"""
Shared helper for talking to the LLM (NVIDIA free API).

    from llm import ask
    text, model_used = ask("your prompt here")

Tries the main model first, then falls back down the list if a model errors
or returns an empty reply. Pauses briefly after every call to stay under the
free rate limit (~40 requests/minute).

Note: some of these are "thinking" models that spend tokens reasoning before
they answer, so max_tokens is generous by default. If a reply comes back
empty, the next model in the list is tried.
"""
import os
import re
import sys
import threading
import time

from openai import OpenAI

MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b",       # main
    "nvidia/nemotron-3.5-super-vl-120b-a12b",  # backup 1
    "poolside/laguna-xs-2.1",                  # backup 2 (fast, answers directly)
    "nvidia/nemotron-3.5-bolt-e4b",            # backup 3 (small)
]

# To try other models without editing this file, set HALLUC_MODELS to a comma-separated list in the terminal, e.g.
#   $env:HALLUC_MODELS="poolside/laguna-xs-2.1,nvidia/nemotron-3-ultra-550b-a55b"
# The first one is used first; the others are backups.
if os.environ.get("HALLUC_MODELS"):
    MODELS = [m.strip() for m in os.environ["HALLUC_MODELS"].split(",") if m.strip()]

# Free-tier limit is about 40 calls per minute. Instead of sleeping after every call, we only make sure
# that calls START at least MIN_INTERVAL seconds apart (about 37 per minute). A lone call never waits.
MIN_INTERVAL = 1.6

_client = None
_client_lock = threading.Lock()
_rate_lock = threading.Lock()
_last_start = 0.0
_stats_lock = threading.Lock()
_stats = {"calls": 0, "seconds": 0.0}


def stats():
    """(number of model calls so far, total seconds spent inside them). Used to time the pipeline stages."""
    with _stats_lock:
        return _stats["calls"], _stats["seconds"]


def _get_client():
    global _client
    with _client_lock:
        if _client is None:
            key = os.environ.get("NVIDIA_API_KEY")
            if not key:
                sys.exit("NVIDIA_API_KEY is not set in this window. Run the $env:NVIDIA_API_KEY=... command again.")
            _client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=key, timeout=120, max_retries=0)
        return _client


def _wait_turn():
    global _last_start
    with _rate_lock:                       # holding the lock while waiting makes parallel callers take turns
        wait = _last_start + MIN_INTERVAL - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_start = time.time()


def _clean(text: str) -> str:
    # some "thinking" models put their reasoning in <think>...</think>; drop it
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def ask(prompt: str, system: str | None = None, max_tokens: int = 3000, temperature: float = 0.2,
        models: list[str] | None = None):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    last_error = None
    for model in (models or MODELS):
        for _attempt in range(2):
            _wait_turn()
            started = time.time()
            try:
                reply = _get_client().chat.completions.create(
                    model=model, messages=messages, max_tokens=max_tokens, temperature=temperature
                )
                text = _clean(reply.choices[0].message.content or "")
                if text:
                    return text, model
                last_error = f"{model}: empty reply (it may have run out of tokens while thinking)"
                break  # retrying the same model rarely helps; go to the next one
            except Exception as e:
                last_error = f"{model}: {str(e)[:100]}"
                time.sleep(5 if "429" in str(e) else 1)   # 429 = too many requests: back off a little longer
            finally:
                with _stats_lock:
                    _stats["calls"] += 1
                    _stats["seconds"] += time.time() - started
    raise RuntimeError(f"All models failed. Last error: {last_error}")
