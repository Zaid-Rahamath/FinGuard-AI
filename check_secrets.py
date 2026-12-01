"""
Run this before every `git push`:   python check_secrets.py
Looks for API keys in your project files (and in git history if git is installed).
"""
import os
import re
import subprocess
import sys

PATTERNS = {
    "NVIDIA key": r"nvapi-[A-Za-z0-9_\-]{20,}",
    "OpenAI-style key": r"sk-[A-Za-z0-9]{20,}",
    "Hugging Face token": r"hf_[A-Za-z0-9]{20,}",
    "AWS key": r"AKIA[0-9A-Z]{16}",
    "key assigned in code": r"""(?i)(api_key|apikey|secret|token)\s*[:=]\s*['"][A-Za-z0-9_\-]{16,}['"]""",
}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules"}
problems = []

for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
    for name in files:
        path = os.path.join(root, name)
        try:
            if os.path.getsize(path) > 8_000_000:
                continue
            text = open(path, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        for label, pat in PATTERNS.items():
            if re.search(pat, text):
                problems.append(f"{label} found in {path}")

gi = open(".gitignore", encoding="utf-8").read() if os.path.exists(".gitignore") else ""
if not gi:
    problems.append("no .gitignore file")
for needed in (".env", "__pycache__/", "data/uploads/"):
    if gi and needed not in gi:
        problems.append(f".gitignore does not list {needed}")
for env in (".env", ".env.local"):
    if os.path.exists(env):
        problems.append(f"{env} exists: make sure it is listed in .gitignore and never committed")

if os.path.isdir(".git"):
    try:
        log = subprocess.run(["git", "log", "-p", "--all"], capture_output=True, text=True, errors="ignore").stdout
        for label, pat in PATTERNS.items():
            if re.search(pat, log):
                problems.append(f"{label} found in git HISTORY. Deleting the file is not enough: change the key.")
    except FileNotFoundError:
        print("git not found, skipped history check")

if problems:
    print("PROBLEMS FOUND:")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print("PASS: no keys found, .gitignore looks right.")
