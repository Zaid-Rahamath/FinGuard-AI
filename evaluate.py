"""
Stage 7b: evaluation.

    python evaluate.py                  # run the verifier on all 155 test claims (about 15-25 minutes)
    python evaluate.py --sample 40      # quick run on a stratified sample of 40 claims
    python evaluate.py --corrections    # also test the correction step on the bad claims it caught
    python evaluate.py --report-only    # re-print the report from saved results, no API calls

    For another document, point it at that document's files, e.g. the real NVIDIA filing:
    python evaluate.py --testset data/testset_nvda.json --filing data/real_10q.htm ^
        --results data/eval_nvda.json --report data/eval_nvda_report.md --corrections

Needs data/testset.json (run build_testset.py first) and your NVIDIA key.
Results are saved after every claim, so if it stops, run it again and it continues.
Writes data/eval_results.json and data/eval_report.md.
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

from build_testset import fix_ok

TESTSET = "data/testset.json"
RESULTS = "data/eval_results.json"
REPORT_MD = "data/eval_report.md"
LABELS = ["supported", "contradicted", "not_found", "error"]
CATEGORIES = ["true_exact", "true_paraphrase", "wrong_number", "wrong_direction", "wrong_entity",
              "invented", "unsupported_cause"]


# ------------------------------------------------------------------ running
def verify_item(index, claim):
    """Same two-step check as Stage 4: 3 passages, then 6 if the first look says not_found."""
    from verify_claims import TOP_K, WIDE_K, verify

    passages = [c.text for _, c in index.search(claim, k=TOP_K)]
    result, _ = verify(claim, passages)
    if result["verdict"] == "not_found":
        wide = [c.text for _, c in index.search(claim, k=WIDE_K)]
        if wide != passages:
            result, _ = verify(claim, wide)
    return result


def correct_item(index, item, res):
    from correct_responses import fix_claim, recheck

    fixed, note = fix_claim(item["claim"], res["evidence"], "")
    if fixed is None:
        return {"fixed": None, "note": note, "fix_ok": False, "recheck": None}
    try:
        r, flags = recheck(index, fixed)
        verdict = r["verdict"]
    except RuntimeError:
        verdict, flags = "error", []
    return {"fixed": fixed, "note": note, "fix_ok": fix_ok(fixed, item["fix"]), "recheck": verdict, "flags": flags}


def pick_sample(items, n):
    rng = random.Random(0)
    by_cat = defaultdict(list)
    for i in items:
        by_cat[i["category"]].append(i)
    chosen = []
    for cat, group in by_cat.items():
        rng.shuffle(group)
        chosen += group[:max(1, round(n * len(group) / len(items)))]
    return sorted(chosen, key=lambda i: i["id"])


# ------------------------------------------------------------------ report
def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "  n/a "


def build_report(results):
    L = []
    n = len(results)
    if not n:
        return "No results yet."
    correct = sum(1 for r in results if r["pred"] == r["gold"])
    L.append(f"CLAIMS TESTED: {n}")
    L.append(f"EXACT-LABEL ACCURACY (supported / contradicted / not_found): {correct}/{n} = {pct(correct, n).strip()}\n")

    L.append("CONFUSION MATRIX (rows = correct label, columns = what the system said)")
    L.append(f"{'':<14}" + "".join(f"{p:>14}" for p in LABELS))
    for g in LABELS[:3]:
        row = [sum(1 for r in results if r["gold"] == g and r["pred"] == p) for p in LABELS]
        L.append(f"{g:<14}" + "".join(f"{x:>14}" for x in row))

    bad = [r for r in results if r["gold"] != "supported"]
    good = [r for r in results if r["gold"] == "supported"]
    tp = sum(1 for r in bad if r["pred"] != "supported")
    fp = sum(1 for r in good if r["pred"] != "supported")
    L.append("\nCATCHING BAD CLAIMS (anything not 'supported' counts as flagged)")
    L.append(f"  recall    (bad claims caught):          {tp}/{len(bad)} = {pct(tp, len(bad)).strip()}")
    L.append(f"  precision (flagged claims truly bad):  {tp}/{tp + fp} = {pct(tp, tp + fp).strip()}")
    L.append(f"  false alarms (true claims flagged):    {fp}/{len(good)} = {pct(fp, len(good)).strip()}")

    L.append("\nBY KIND OF CLAIM")
    L.append(f"{'category':<20}{'n':>4}  {'right label':>11}  {'flagged as bad':>14}")
    for cat in CATEGORIES:
        rs = [r for r in results if r["category"] == cat]
        if not rs:
            continue
        L.append(f"{cat:<20}{len(rs):>4}  {pct(sum(1 for r in rs if r['pred'] == r['gold']), len(rs)):>11}  "
                 f"{pct(sum(1 for r in rs if r['pred'] != 'supported'), len(rs)):>14}")
    L.append("  (for true_* rows, 'flagged as bad' should be LOW; for all the others it should be HIGH)")

    cor = [r for r in results if r.get("correction")]
    if cor:
        ok_fix = [r for r in cor if r["correction"]["fix_ok"]]
        passed = [r for r in cor if r["correction"]["recheck"] == "supported"]
        fooled = [r for r in passed if not r["correction"]["fix_ok"]]
        both = [r for r in passed if r["correction"]["fix_ok"]]
        caught_wrong = [r for r in results if r["gold"] == "contradicted" and r["pred"] == "contradicted"]
        L.append(f"\nCORRECTIONS (tried on {len(cor)} of {len(caught_wrong)} wrong claims that the system labeled contradicted)")
        L.append(f"  fix contains the right fact:               {len(ok_fix)}/{len(cor)} = {pct(len(ok_fix), len(cor)).strip()}")
        L.append(f"  fix passed the re-check:                   {len(passed)}/{len(cor)} = {pct(len(passed), len(cor)).strip()}")
        L.append(f"  passed re-check AND has the right fact:    {len(both)}/{len(cor)} = {pct(len(both), len(cor)).strip()}")
        L.append(f"  passed re-check but WRONG fact (fooled it): {len(fooled)}")
        L.append(f"  model could not produce a fix:             {sum(1 for r in cor if r['correction']['fixed'] is None)}")

    wrong = [r for r in results if r["pred"] != r["gold"]]
    L.append(f"\nMISTAKES ({len(wrong)})")
    for r in wrong:
        L.append(f"\n  [{r['category']}] correct: {r['gold']} | system said: {r['pred']}")
        L.append(f"    claim:    {r['claim']}")
        if r.get("evidence"):
            L.append(f"    evidence: {r['evidence']}")
        if r.get("reason"):
            L.append(f"    reason:   {r['reason']}")
    bad_fixes = [r for r in cor if not r["correction"]["fix_ok"]]
    if bad_fixes:
        L.append(f"\nFIXES THAT MISSED THE RIGHT FACT ({len(bad_fixes)})")
        for r in bad_fixes:
            L.append(f"\n  claim:   {r['claim']}\n  needed:  {r['fix']}\n  got:     {r['correction']['fixed'] or r['correction']['note']}")
    return "\n".join(L)


# -------------------------------------------------------------------- main
def main():
    global TESTSET, RESULTS, REPORT_MD
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--corrections", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--testset", default=None, help="test set file (default: the Acme one)")
    ap.add_argument("--filing", default=None, help="filing to check claims against (default: the Acme report)")
    ap.add_argument("--results", default=None, help="where to save results")
    ap.add_argument("--report", default=None, help="where to save the written report")
    args = ap.parse_args()
    TESTSET = args.testset or TESTSET
    RESULTS = args.results or RESULTS
    REPORT_MD = args.report or REPORT_MD

    items = json.load(open(TESTSET, encoding="utf-8"))
    saved = {}
    if os.path.exists(RESULTS):
        saved = {r["id"]: r for r in json.load(open(RESULTS, encoding="utf-8"))}
    by_id = {i["id"]: i for i in items}

    def save():
        with open(RESULTS, "w", encoding="utf-8") as f:
            json.dump(list(saved.values()), f, indent=2, ensure_ascii=False)

    def finish():
        valid = [r for r in saved.values() if r["id"] in by_id and by_id[r["id"]]["claim"] == r["claim"]]
        text = build_report(sorted(valid, key=lambda r: r["id"]))
        print("\n" + "=" * 70 + "\n" + text)
        with open(REPORT_MD, "w", encoding="utf-8") as f:
            f.write("```\n" + text + "\n```\n")
        print(f"\nSaved to {RESULTS} and {REPORT_MD}")

    if args.report_only:
        finish()
        return

    from retrieval import Index
    from verify_claims import FILING

    index = Index.from_file(args.filing or FILING)
    print(f"retrieval backend: {index.name}\n")
    todo = pick_sample(items, args.sample) if args.sample else items

    for n, item in enumerate(todo, 1):
        old = saved.get(item["id"])
        if old and old["claim"] == item["claim"] and old["pred"] != "error":
            continue
        try:
            res = verify_item(index, item["claim"])
        except RuntimeError as e:
            res = {"verdict": "error", "evidence": "", "reason": str(e)[:150]}
        saved[item["id"]] = {"id": item["id"], "claim": item["claim"], "gold": item["gold"],
                             "category": item["category"], "fix": item["fix"], "pred": res["verdict"],
                             "evidence": res["evidence"], "reason": res["reason"]}
        save()
        mark = "OK  " if res["verdict"] == item["gold"] else "MISS"
        print(f"[{n}/{len(todo)}] {mark} {item['gold']:<12} -> {res['verdict']:<12} "
              f"{item['category']:<17} {item['claim'][:36]}", flush=True)

    if args.corrections:
        chosen_ids = {i["id"] for i in todo}
        targets = [r for r in saved.values() if r["id"] in chosen_ids and r["gold"] == "contradicted"
                   and r["pred"] == "contradicted" and r["evidence"] and "correction" not in r]
        print(f"\nTesting corrections on {len(targets)} claims...\n")
        for n, r in enumerate(targets, 1):
            r["correction"] = correct_item(index, by_id[r["id"]], r)
            save()
            c = r["correction"]
            print(f"[{n}/{len(targets)}] {'OK  ' if c['fix_ok'] else 'MISS'} recheck={c['recheck']} "
                  f"fix: {c['fixed'] or c['note']}", flush=True)

    save()
    finish()


if __name__ == "__main__":
    main()
