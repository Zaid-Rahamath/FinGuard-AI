"""
Stage 7a: build a labeled test set from the Acme report.

    python build_testset.py

Every test claim is written by hand around a fact in data/sample_filing.txt, so its correct label is
known by construction:

    true_exact          restates the report                      -> supported
    true_paraphrase     same fact, different wording or units    -> supported
    wrong_number        a number is changed                      -> contradicted
    wrong_direction     up/down, raised/lowered, etc. is flipped -> contradicted
    wrong_entity        wrong name, region, month or purpose     -> contradicted
    invented            plausible fact the report never mentions -> not_found
    unsupported_cause   a "because..." the report never states   -> not_found

For wrong claims, "fix" says what a correct fix must contain: a list of groups that must ALL appear,
where each group is alternatives separated by "|" (e.g. "increase|up|rose").

Claims that would be genuinely ambiguous (arithmetic the report does not state, differently-worded
causes, etc.) are deliberately left out so that every label is clear-cut.
Writes data/testset.json
"""
import json
import re
from collections import Counter


def _alt_in(alt, text):
    alt = alt.strip().lower()
    if re.search(r"\d", alt):
        return alt in text
    return re.search(r"\b" + re.escape(alt), text) is not None


def fix_ok(text, fix):
    """True if the text contains every required group (any alternative in the group will do)."""
    t = text.lower()
    return all(any(_alt_in(a, t) for a in group.split("|")) for group in fix)


def build_items():
    items = []

    def add(cat, gold, claim, fix=None):
        items.append({"category": cat, "gold": gold, "claim": claim, "fix": list(fix or [])})

    T = lambda c: add("true_exact", "supported", c)
    P = lambda c: add("true_paraphrase", "supported", c)
    N = lambda c, *f: add("wrong_number", "contradicted", c, f)
    D = lambda c, *f: add("wrong_direction", "contradicted", c, f)
    E = lambda c, *f: add("wrong_entity", "contradicted", c, f)
    I = lambda c: add("invented", "not_found", c)
    C = lambda c: add("unsupported_cause", "not_found", c)

    # ---- revenue
    T("Acme Corp's total revenue for the third quarter was $4.8 billion.")
    T("Acme Corp's revenue increased 9% compared with the same quarter last year.")
    P("Third-quarter revenue at Acme came in at $4.8B.")
    P("Acme's sales rose 9% year over year in the third quarter.")
    N("Acme Corp's total revenue for the third quarter was $5.4 billion.", "4.8")
    N("Acme Corp's revenue increased 12% compared with the same quarter last year.", "9%")
    D("Acme Corp's revenue decreased 9% compared with the same quarter last year.", "increase|up|grew|rose|higher", "9%")
    # ---- cloud
    T("Acme Corp's cloud services revenue was $2.9 billion in the third quarter.")
    T("Cloud services accounted for 60% of Acme Corp's total revenue.")
    T("Acme Corp's cloud services revenue grew 18% year over year.")
    P("Cloud revenue at Acme reached $2.9B.")
    P("Roughly 60 percent of Acme's sales came from cloud services.")
    N("Acme Corp's cloud services revenue was $3.4 billion in the third quarter.", "2.9")
    N("Cloud services accounted for 45% of Acme Corp's total revenue.", "60%")
    N("Acme Corp's cloud services revenue grew 25% year over year.", "18%")
    D("Acme Corp's cloud services revenue declined 18% year over year.", "up|grew|increase|rose", "18%")
    # ---- hardware
    T("Acme Corp's hardware revenue declined 4% to $1.3 billion.")
    T("Acme Corp's hardware revenue declined because customers delayed refresh cycles.")
    P("Hardware sales fell 4% as customers postponed refresh cycles.")
    N("Acme Corp's hardware revenue declined 9% to $1.3 billion.", "4%")
    N("Acme Corp's hardware revenue declined 4% to $2.1 billion.", "1.3")
    D("Acme Corp's hardware revenue grew 4% to $1.3 billion.", "declined|decreased|fell|down", "4%")
    # ---- support services
    T("Acme Corp's support and professional services revenue was $0.6 billion.")
    P("Support and professional services brought in $600 million at Acme.")
    N("Acme Corp's support and professional services revenue was $0.9 billion.", "0.6")
    D("Acme Corp's support and professional services revenue grew 10% year over year.", "flat")
    # ---- regions
    T("Acme Corp's Asia Pacific revenue grew 12% to $0.8 billion.")
    T("Acme Corp's Europe, Middle East and Africa revenue grew 11% to $1.4 billion.")
    T("Acme Corp's Americas revenue grew 7% to $2.6 billion.")
    P("Revenue in the Americas rose 7% to $2.6B at Acme.")
    T("New data center capacity in Singapore and Mumbai helped Asia Pacific revenue.")
    N("Acme Corp's Asia Pacific revenue grew 7% to $0.8 billion.", "12%")
    N("Acme Corp's Europe, Middle East and Africa revenue grew 11% to $2.6 billion.", "1.4")
    E("Acme Corp's Americas revenue grew 12% to $0.8 billion.", "7%", "2.6")
    E("New data center capacity in Tokyo and Seoul helped Asia Pacific revenue.", "Singapore", "Mumbai")
    # ---- profitability
    T("Acme Corp's gross margin was 61.5% in the third quarter.")
    T("Acme Corp's operating income was $890 million.")
    P("Acme's gross margin came to 61.5 percent.")
    P("Operating income of $890M represented 18.5% of Acme's revenue.")
    N("Acme Corp's gross margin was 64.2% in the third quarter.", "61.5%")
    N("Acme Corp's gross margin was 61.5%, compared with 55.0% in the prior year quarter.", "59.8%")
    N("Acme Corp's operating income was $1.2 billion.", "890")
    D("Acme Corp's gross margin declined from the prior year quarter.", "61.5%", "59.8%")
    # ---- net profit and EPS
    T("Acme Corp's net profit for the quarter was $620 million.")
    T("Acme Corp's diluted earnings per share were $1.24.")
    T("Acme Corp's net profit was up 40% from $443 million in the same quarter last year.")
    P("Acme earned $620M in net profit during the quarter.")
    P("Acme's diluted EPS came in at $1.24, up from $0.89.")
    N("Acme Corp's net profit for the quarter was $750 million.", "620")
    N("Acme Corp's diluted earnings per share were $1.58.", "1.24")
    N("Acme Corp's net profit was up 25% from the same quarter last year.", "40%")
    N("Acme Corp's net profit doubled from the same quarter last year.", "40%")
    D("Acme Corp's net profit declined 40% from $443 million in the same quarter last year.", "up|increase|grew|rose", "40%")
    D("Acme Corp's diluted earnings per share fell to $1.24 from $0.89.", "1.24", "0.89")
    # ---- operating expenses
    T("Acme Corp's operating expenses increased 5% to $2.07 billion.")
    T("Acme Corp's research and development expense was $780 million.")
    T("Acme Corp's sales and marketing expense was $890 million.")
    T("Acme Corp's general and administrative expense was $400 million.")
    P("Acme's R&D spending came to $780M.")
    N("Acme Corp's operating expenses increased 8% to $2.07 billion.", "5%")
    N("Acme Corp's research and development expense was $950 million.", "780")
    N("Acme Corp's sales and marketing expense was $400 million.", "890")
    N("Acme Corp's general and administrative expense was $890 million.", "400")
    D("Acme Corp's operating expenses decreased 5% to $2.07 billion.", "increase|rose|up|grew", "5%")
    # ---- liquidity
    T("Acme Corp's cash flow from operations was $1.1 billion for the quarter.")
    T("Acme Corp's capital expenditures were $520 million.")
    T("Acme Corp ended the quarter with $7.3 billion in cash and short-term investments.")
    T("Acme Corp's capital expenditures were mostly for data center expansion.")
    P("Acme's operating cash flow was $1.1B in the quarter.")
    P("Acme's cash and short-term investments totaled $7.3B at quarter end.")
    N("Acme Corp's cash flow from operations was $1.9 billion for the quarter.", "1.1")
    N("Acme Corp's capital expenditures were $850 million.", "520")
    N("Acme Corp ended the quarter with $5.1 billion in cash and short-term investments.", "7.3")
    E("Acme Corp's capital expenditures were mostly for hiring and office expansion.", "data center")
    # ---- debt and capital return
    T("Acme Corp's total debt was $3.2 billion at the end of the quarter.")
    T("Acme Corp repurchased 4.1 million shares for $410 million.")
    T("Acme Corp paid a quarterly dividend of $0.30 per share.")
    T("Acme Corp's total debt was unchanged from the prior quarter.")
    P("Acme bought back 4.1 million of its shares at a cost of $410M.")
    P("The quarterly dividend at Acme was 30 cents per share.")
    N("Acme Corp's total debt was $4.5 billion at the end of the quarter.", "3.2")
    N("Acme Corp repurchased 6.2 million shares for $410 million.", "4.1 million")
    N("Acme Corp paid a quarterly dividend of $0.45 per share.", "0.30")
    N("Acme Corp repurchased 4.1 million shares for $640 million.", "410")
    D("Acme Corp's total debt increased from the prior quarter.", "unchanged")
    # ---- employees
    T("Acme Corp employed approximately 28,500 people at quarter end.")
    T("Acme Corp's headcount increased by 1,900 from the prior year.")
    T("Acme Corp's headcount increase was mostly in engineering and sales roles.")
    P("Acme had roughly 28,500 employees at the end of the quarter.")
    N("Acme Corp employed approximately 31,000 people at quarter end.", "28,500")
    N("Acme Corp's headcount increased by 4,200 from the prior year.", "1,900")
    D("Acme Corp's headcount decreased by 1,900 from the prior year.", "increase|up|grew|rose|added", "1,900")
    E("Acme Corp's headcount increase was mostly in manufacturing and support roles.", "engineering", "sales")
    # ---- guidance
    T("Management expects fourth quarter revenue between $5.0 billion and $5.2 billion.")
    T("The board reaffirmed full-year fiscal 2026 revenue guidance of $18.9 billion to $19.3 billion.")
    N("Management expects fourth quarter revenue between $4.4 billion and $4.6 billion.", "5.0", "5.2")
    N("The board reaffirmed full-year fiscal 2026 revenue guidance of $17.5 billion to $18.0 billion.", "18.9", "19.3")
    D("The board raised its full-year fiscal 2026 revenue guidance.", "reaffirmed")
    D("The board lowered its full-year fiscal 2026 revenue guidance.", "reaffirmed")
    # ---- risk factors
    T("The five largest customers accounted for 22% of Acme Corp's total revenue.")
    T("A stronger U.S. dollar reduced Acme Corp's revenue growth by approximately 1 percentage point.")
    P("About 22 percent of Acme's revenue came from its five biggest customers.")
    N("The five largest customers accounted for 40% of Acme Corp's total revenue.", "22%")
    N("A stronger U.S. dollar reduced Acme Corp's revenue growth by approximately 4 percentage points.", "1 percentage")
    D("A weaker U.S. dollar reduced Acme Corp's revenue growth by approximately 1 percentage point.", "stronger")
    # ---- legal
    T("In August the company received a request for information from a regulator regarding its data retention practices.")
    T("Acme Corp does not currently expect a material financial impact from the regulatory request.")
    T("Acme Corp is cooperating with the regulator.")
    P("A regulator asked Acme for information about its data retention practices in August.")
    E("In March the company received a request for information from a regulator regarding its data retention practices.", "August")
    E("In August the company received a request for information from a regulator regarding its pricing practices.", "data retention")
    D("Acme Corp expects a material financial impact from the regulatory request.", "does not currently expect|not expect")
    D("Acme Corp is not cooperating with the regulator.", "is cooperating")
    # ---- leadership
    T("Dana Whitfield is Chief Executive Officer of Acme Corp.")
    T("Ravi Menon became Chief Financial Officer effective July 1.")
    T("Dana Whitfield has led Acme Corp since 2019.")
    T("Acme Corp's prior CFO retired.")
    P("Ravi Menon took over as Acme's CFO on July 1 after the previous CFO retired.")
    E("Ravi Menon is Chief Executive Officer of Acme Corp.", "Dana Whitfield")
    E("Dana Whitfield became Chief Financial Officer effective July 1.", "Ravi Menon")
    E("Dana Whitfield has led Acme Corp since 2022.", "2019")
    E("Ravi Menon became Chief Financial Officer effective October 1.", "July 1")
    E("Acme Corp's prior CFO was fired.", "retire")

    # ---- invented facts (plausible, never mentioned)
    for c in [
        "Acme Corp opened a new office in Tokyo.",
        "Acme Corp completed the acquisition of a cybersecurity startup for $300 million.",
        "Acme Corp announced a 2-for-1 stock split.",
        "Acme Corp's board approved a new $1 billion share repurchase program.",
        "Acme Corp launched a new line of artificial intelligence chips.",
        "Acme Corp's CEO announced plans to retire next year.",
        "Acme Corp was added to the S&P 500 index during the quarter.",
        "Acme Corp's customer satisfaction score reached 92%.",
        "Acme Corp signed a multi-year cloud contract with a major airline.",
        "Acme Corp's effective tax rate was 17% in the quarter.",
        "Acme Corp's inventory increased 15% during the quarter.",
        "Acme Corp issued $500 million in new senior notes.",
        "Acme Corp's cloud backlog reached $12 billion.",
        "Acme Corp closed two data centers in Europe.",
        "Acme Corp's churn rate was 3% in the quarter.",
        "Acme Corp's quarterly dividend will increase next quarter.",
        "Acme Corp reported a one-time restructuring charge of $120 million.",
        "Acme Corp's chief operating officer left the company in August.",
        "Acme Corp's employees received a 4% average pay raise.",
        "Acme Corp's largest customer is a government agency.",
        "Acme Corp's stock price rose 6% after the earnings release.",
        "Acme Corp plans to open a data center in Brazil next year.",
        "Acme Corp's subscription renewal rate was 96%.",
        "Acme Corp has a manufacturing plant in Vietnam.",
        "Acme Corp's net profit margin exceeded the industry average.",
    ]:
        I(c)

    # ---- causes the report never states
    for c in [
        "Acme Corp's revenue grew 9% because of strong demand for artificial intelligence products.",
        "Acme Corp's cloud services revenue grew 18% thanks to a price increase.",
        "Acme Corp's net profit rose 40% mainly because of lower taxes.",
        "Acme Corp's diluted earnings per share rose because of the share buybacks.",
        "Acme Corp's capital expenditures were driven by demand from artificial intelligence customers.",
        "Acme Corp's total debt was unchanged because the company had no refinancing needs.",
        "Acme Corp's headcount grew because of the company's expansion into Asia.",
    ]:
        C(c)

    return items


def main():
    report = open("data/sample_filing.txt", encoding="utf-8").read()
    report_low = report.lower()
    items = build_items()
    problems = []

    # sanity checks on my own test set
    claims = [i["claim"] for i in items]
    dupes = [c for c, n in Counter(claims).items() if n > 1]
    if dupes:
        problems.append(f"duplicate claims: {dupes}")
    num = re.compile(r"\d[\d,]*\.?\d*")
    report_nums = {n.replace(",", "").rstrip(".") for n in num.findall(report)}
    for i in items:
        for group in i["fix"]:
            if not any(_alt_in(a, report_low) for a in group.split("|")):
                problems.append(f"fix term not in the report: {group!r} for {i['claim']!r}")
        if i["category"] == "true_exact":
            missing = {n.replace(",", "").rstrip(".") for n in num.findall(i["claim"])} - report_nums
            if missing:
                problems.append(f"number not in the report {sorted(missing)}: {i['claim']!r}")
        if i["gold"] == "contradicted" and not i["fix"]:
            problems.append(f"contradicted claim without fix terms: {i['claim']!r}")
    if problems:
        print("PROBLEMS FOUND:")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)

    for n, i in enumerate(items, 1):
        i["id"] = f"t{n:03d}"
    with open("data/testset.json", "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)

    print(f"Built {len(items)} test claims -> data/testset.json (all sanity checks passed)\n")
    print(f"{'category':<20} {'gold label':<14} count")
    seen = Counter((i["category"], i["gold"]) for i in items)
    for (cat, gold), n in sorted(seen.items()):
        print(f"{cat:<20} {gold:<14} {n}")


if __name__ == "__main__":
    main()
