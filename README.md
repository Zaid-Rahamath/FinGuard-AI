# FinGuard AI

A tool that checks whether an AI's answer about a company matches the company's own filing.

Chatbots will happily tell you a company's revenue was $79 billion when the 10-Q says $89 billion. This project takes
an AI answer, breaks it into single facts, looks each one up in the filing, and tells you which facts the filing
backs up, which ones it contradicts, and which ones it never mentions. If a fact is wrong, it tries to rewrite it
from the filing and checks the rewrite again.

## How it works

1. The filing (.htm, .txt or .pdf) is cleaned up and cut into passages.
2. The answer is split into short claims, one fact each (`extract_claims.py`).
3. For every claim I search the filing using sentence embeddings (BAAI/bge-small-en-v1.5) mixed with TF-IDF
   (`retrieval.py`).
4. An LLM compares the claim to the top 3 passages and answers supported, contradicted or not found. The code then
   checks that the quote it gave really is in the passages and that the numbers match (`verify_claims.py`).
   If the answer is "not found" it searches again with 6 passages before giving up.
5. Each claim gets a confidence value and the whole answer gets a reliability score (`score_responses.py`).
6. Contradicted claims are rewritten using only the evidence, then verified again. A rewrite is only kept if it
   passes (`correct_responses.py`).

"Not found" does not mean false. It only means the filing doesn't say it.

I didn't train any model. Everything runs on pretrained models through NVIDIA's free API (`llm.py`).

## Results

I tested on claims where I already knew the right label, so the verdicts could be scored.

- ACME report (a made-up company I wrote the test for): 154 of 155 labels right. All 92 wrong claims caught, 0 false
  alarms on the 63 true ones.
- NVIDIA 10-Q with Nemotron Ultra: 115 of 118 right (97.5%). All 76 wrong claims caught, 0 false alarms on 42 true
  claims. All 52 contradicted claims were corrected with the right fact.
- Same test with Laguna XS 2.1: 112 of 118 right (94.9%). It caught 70 of 76 wrong claims, 0 false alarms.
  It is about 4 to 5 times faster, but missed 6 wrong claims, so Ultra is the default.

I also ran 20 questions on the NVIDIA 10-Q twice, once with the filing and once without. 19 of the 20 answers
written with the filing came out supported, and all 20 answers written from memory got flagged.

These are my own test sets, so don't read them as accuracy on every possible answer. A check with Ultra takes
about one to two minutes.

## Running it

You need Python 3.10+ and a free NVIDIA API key (from build.nvidia.com). On Windows, in the VS Code terminal:

```
pip install -r requirements.txt
$env:NVIDIA_API_KEY="your-key"
python server.py
```

It opens http://localhost:8000. Put filings in the `data` folder or add one with the + button. The sparkle button
asks the AI to answer your question without the filing so you can check a made-up answer. You can switch to the fast
model in Settings.

Don't put your key in any file. `python check_secrets.py` scans the project for keys, run it before pushing.

To rerun the tests:

```
python build_testset.py
python evaluate.py --report-only
python run_real.py --limit 5
```

`evaluate.py` and `run_real.py` call the API, so they take a while on the free tier. `--report-only` just prints the
saved results.

## What's in the folder

- `server.py` and `ui/index.html`: the interface and the small local server behind it
- `pipeline.py`: runs the steps in order
- `retrieval.py`, `extract_claims.py`, `verify_claims.py`, `score_responses.py`, `correct_responses.py`: the steps
- `llm.py`: talks to the NVIDIA API and falls back to other models if one fails
- `evaluate.py`, `run_real.py`, `build_testset.py`, `benchmark_models.py`, `eval_retrieval.py`: testing and benchmarks
- `data/`: filings, test sets and saved results

## Known problems

- Tables in HTML filings are skipped, so a claim that only appears in a table can come back "not found".
- The model sometimes gets one wrong. For example it labelled "repurchased 49 million shares" as not found when the
  filing says 94 million. Always read the evidence next to the verdict.
- The reliability score is a rough estimate, not a probability.
- Text hidden inside a filing or an answer could try to push the model toward a verdict.
- Whatever you check is sent to NVIDIA's API, so don't use confidential documents.

More in [SECURITY.md](SECURITY.md).

## Author

Zaid Rahamath. GitHub: Zaid Rahamath. LinkedIn: Zaid Rahamath.
## Screenshots

![FinGuard AI Interface](Screenshots/home.png)