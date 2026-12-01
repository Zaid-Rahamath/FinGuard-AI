"""
FinGuard AI - demo page (dark theme, three panels: Sources / Answer / Evidence).

    python -m streamlit run app.py

Needs NVIDIA_API_KEY set in the same terminal window.
"""
import glob
import html
import os

import streamlit as st

from pipeline import check_answer, load_index

st.set_page_config(page_title="FinGuard AI", layout="wide", initial_sidebar_state="collapsed")

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');
html,body,.stApp{background:#0B0C0D;color:#F1F0EB;font-family:Inter,sans-serif}
header[data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="stToolbar"],footer{display:none}
.block-container{max-width:1600px;padding:1.2rem 1.5rem 1rem}
div[data-testid="stVerticalBlockBorderWrapper"]{background:#141516;border:1px solid #26282B;border-radius:14px}
.eyebrow{font-size:11px;letter-spacing:.12em;color:#A3A3A3;font-weight:600;margin:2px 0 10px}
.brand{font-weight:700;font-size:20px;padding-top:6px}.brand b{color:#F3B84F}
.tag{text-align:right;color:#A3A3A3;font-size:12px;padding-top:12px}
.src{display:flex;justify-content:space-between;padding:10px 12px;border-radius:8px;color:#A3A3A3;font-size:13px;margin-bottom:4px;word-break:break-all}
.src.on{background:#1F2022;color:#F1F0EB;border-left:3px solid #F3B84F}
.legend{font-size:12px;color:#A3A3A3;line-height:1.9}
.hd{display:flex;justify-content:space-between;align-items:center}
.dots{display:inline-flex;gap:6px;align-items:center;font-size:11px;letter-spacing:.12em;color:#A3A3A3}
.dot{width:10px;height:10px;border-radius:50%;background:#3A3C40;display:inline-block}.dot.on{background:#F3B84F}
.pill{display:inline-block;padding:4px 12px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid #3A3C40;margin-right:8px}
.pill.ok{color:#6FBF8E;border-color:#2F6B4A}.pill.bad{color:#E0786E;border-color:#8A3A34}.pill.warn{color:#F3B84F;border-color:#8A6A25}
.claim{padding:12px 14px;border-radius:10px;background:#1B1C1E;margin-bottom:10px;border-left:3px solid #3A3C40;font-size:14px;line-height:1.5}
.claim.supported{border-left-color:#4C9A70}.claim.contradicted{border-left-color:#C0554C}.claim.not_found{border-left-color:#B88A38}
.v{font-size:11px;font-weight:700;letter-spacing:.08em;margin-right:8px}
.supported .v{color:#6FBF8E}.contradicted .v{color:#E0786E}.not_found .v{color:#F3B84F}
.chip{display:inline-block;margin-left:8px;padding:0 7px;border:1px solid #F3B84F;color:#F3B84F;border-radius:5px;font-size:11px;font-family:'JetBrains Mono',monospace}
.sub{color:#A3A3A3;font-size:12px;margin-top:6px;line-height:1.5}
.corr{border:1px solid #2F6B4A;background:#16201B;padding:14px;border-radius:10px;font-size:14px;line-height:1.55;margin-bottom:6px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:8px}
.fc{background:#1B1C1E;border:1px solid #2A2C2F;border-radius:10px;padding:12px;font-size:12px;color:#A3A3A3;min-height:96px}
.fc b{color:#F1F0EB;font-size:14px}
.bar{height:3px;background:#2A2C2F;border-radius:2px;margin-top:8px}.bar i{display:block;height:3px;background:#F3B84F;border-radius:2px}
.ev{display:flex;gap:10px;padding:10px;border-radius:8px;background:#1B1C1E;margin-bottom:8px;font-size:12px;color:#A3A3A3;line-height:1.4}
.ev b{color:#F3B84F;font-size:16px}.ev em{margin-left:auto;font-style:normal;color:#F1F0EB;font-family:'JetBrains Mono',monospace}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.prev{background:#1B1C1E;border:1px solid #2A2C2F;border-radius:8px;padding:10px;font-size:11px;line-height:1.45;color:#A3A3A3;height:210px;overflow:hidden}
.prev.first{border-color:#F3B84F}.prev mark{background:rgba(243,184,79,.35);color:#F1F0EB;border-radius:2px}
.prev i{display:inline-block;margin-bottom:6px;padding:0 7px;border:1px solid #3A3C40;border-radius:4px;color:#F1F0EB;font-style:normal}
.empty{color:#A3A3A3;font-size:14px;padding:40px 0;text-align:center}
.stTextInput input,.stTextArea textarea,div[data-baseweb="select"]>div{background:#1B1C1E!important;color:#F1F0EB!important;border:1px solid #2A2C2F!important;border-radius:10px!important}
button[kind="primary"],[data-testid="stBaseButton-primary"]{background:#F3B84F!important;color:#0B0C0D!important;border:none!important;font-weight:600!important;border-radius:10px!important}
button[kind="secondary"],[data-testid="stBaseButton-secondary"]{background:#1B1C1E!important;color:#F1F0EB!important;border:1px solid #2A2C2F!important;border-radius:8px!important}
details{background:#1B1C1E;border:1px solid #2A2C2F!important;border-radius:10px}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)


def h(text):
    """HTML-escape text; also stop Streamlit from reading $...$ as math."""
    return html.escape(str(text)).replace("$", "&#36;")


def highlight(text, quote):
    text, q = str(text), (quote or "").strip()
    i = text.find(q) if q else -1
    if i < 0:
        return h(text)
    return h(text[:i]) + "<mark>" + h(q) + "</mark>" + h(text[i + len(q):])


@st.cache_resource(show_spinner="Reading and indexing the filing (first time only)...")
def get_index(path):
    return load_index(path)


EXAMPLES = {
    "bad": ("What was NVIDIA's Data Center revenue, and what did NVIDIA do with share buybacks?",
            "NVIDIA's Data Center revenue was $79.0 billion in the second quarter of fiscal year 2027, up 71% from a year ago. "
            "NVIDIA repurchased 49 million shares for $19.7 billion. NVIDIA also announced a 10-for-1 stock split."),
    "good": ("What was NVIDIA's gross margin in the second quarter?",
             "NVIDIA's gross margin increased to 75.0% in the second quarter of fiscal year 2027, compared with 72.4% "
             "a year earlier, due to improved mix from Blackwell Ultra."),
}


def load_example(which):
    st.session_state["question"], st.session_state["answer"] = EXAMPLES[which]


def request_run():
    st.session_state["run"] = True


for k, v in (("question", ""), ("answer", ""), ("result", None), ("run", False)):
    st.session_state.setdefault(k, v)

files = sorted(glob.glob("data/*.htm") + glob.glob("data/*.html") + glob.glob("data/*.txt"))
filing = st.session_state.get("filing") or (files[0] if files else "")
status = st.empty()

# ------------------------------------------------------------------ run the check (before drawing the panels)
if st.session_state["run"]:
    st.session_state["run"] = False
    ans = st.session_state["answer"].strip()
    if not ans:
        pass
    elif not os.environ.get("NVIDIA_API_KEY"):
        st.session_state["result"] = {"error": "NVIDIA_API_KEY is not set in this terminal window. Close this page, "
                                               "set the key, and run the app again."}
    elif not filing or not os.path.exists(filing):
        st.session_state["result"] = {"error": "No filing found. Put real_10q.htm (or another filing) in the data folder."}
    else:
        index = get_index(filing)
        bar = status.progress(0.0, text="Starting...")

        def progress(done, total, message):
            bar.progress(min(done / max(total, 1), 1.0), text=message)

        st.session_state["result"] = check_answer(index, st.session_state["question"], ans,
                                                  st.session_state.get("company") or "the company", progress=progress)
        status.empty()

res = st.session_state["result"]
ok = res is not None and "error" not in res


def build_evidence(r):
    """One cited passage per claim (the one that holds the quoted evidence, else the top hit)."""
    ev, refs = [], {}
    for ci, c in enumerate(r["claims"]):
        if not c["retrieved"]:
            continue
        quote = c.get("evidence") or ""
        pick = next((j for j, p in enumerate(c["retrieved"]) if quote and quote in p["text"]), 0)
        p = c["retrieved"][pick]
        n = next((i for i, e in enumerate(ev) if e["text"] == p["text"]), None)
        if n is None:
            ev.append({"text": p["text"], "score": p["score"], "verdict": c["verdict"], "quote": quote})
            n = len(ev) - 1
        elif quote and not ev[n]["quote"]:
            ev[n]["quote"] = quote
        refs[ci] = n + 1
    return ev, refs


evidence, refs = build_evidence(res) if ok else ([], {})

# ------------------------------------------------------------------ top bar
t1, t2, t3 = st.columns([1.3, 5, 1.7])
t1.markdown('<div class="brand"><b>✺</b> FinGuard AI</div>', unsafe_allow_html=True)
t2.text_input("Question", key="question", label_visibility="collapsed",
              placeholder="Question the answer was responding to (optional)")
t3.markdown(f'<div class="tag">Trusted document: {h(os.path.basename(filing) or "none")}</div>', unsafe_allow_html=True)

left, mid, right = st.columns([1.05, 2.4, 1.35], gap="medium")

# ------------------------------------------------------------------ LEFT: sources
with left.container(border=True):
    st.markdown('<div class="eyebrow">SOURCES</div>', unsafe_allow_html=True)
    rows = "".join(
        f'<div class="src{" on" if f == filing else ""}"><span>{h(os.path.basename(f))}</span>'
        f'<span>{os.path.getsize(f) // 1024} KB</span></div>' for f in files)
    st.markdown(rows or '<div class="sub">No filings found in the data folder.</div>', unsafe_allow_html=True)
    st.selectbox("Trusted document", files or ["(none)"], key="filing", label_visibility="collapsed")
    st.text_input("Company name", value="NVIDIA", key="company", help="Used so each claim names the company.")
    st.markdown(
        '<div class="eyebrow" style="margin-top:18px">HOW TO READ</div><div class="legend">'
        '<span style="color:#6FBF8E">●</span> <b>Supported</b>: the filing says it<br>'
        '<span style="color:#E0786E">●</span> <b>Contradicted</b>: the filing says something different<br>'
        '<span style="color:#F3B84F">●</span> <b>Not found</b>: the filing does not mention it. Not the same as false.<br>'
        '<span style="color:#A3A3A3">Limits: tables in the filing are not read yet, and checking takes a while on free models.</span>'
        '</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ MIDDLE: answer
with mid.container(border=True):
    score = res.get("score") if ok else None
    on = 0 if score is None else round(score * 5)
    dots = "".join(f'<span class="dot{" on" if i < on else ""}"></span>' for i in range(5))
    st.markdown(f'<div class="hd"><div class="eyebrow">ANSWER</div><div class="dots">CONFIDENCE&nbsp;{dots}</div></div>',
                unsafe_allow_html=True)
    if res is None:
        st.markdown('<div class="empty">Paste an AI answer below (or load an example) and press Check answer.</div>',
                    unsafe_allow_html=True)
    elif not ok:
        st.error(res["error"])
    else:
        cls = {"SUPPORTED": "ok", "UNRELIABLE": "bad"}.get(res["label"], "warn")
        sc = "n/a" if res["score"] is None else f"{res['score']:.2f}"
        st.markdown(f'<span class="pill {cls}">{h(res["label"])}</span><span class="pill">Reliability {sc}</span>'
                    f'<span class="pill">{res["seconds"]} s</span>', unsafe_allow_html=True)
        st.markdown('<div class="eyebrow" style="margin-top:16px">CLAIM BY CLAIM</div>', unsafe_allow_html=True)
        if not res["claims"]:
            st.info("No checkable factual claims were found in this answer.")
        for ci, c in enumerate(res["claims"]):
            chip = f'<span class="chip">{refs[ci]}</span>' if ci in refs else ""
            detail = c["evidence"] and f"Evidence from the filing: {c['evidence']}" or c["reason"] and f"Reason: {c['reason']}" or ""
            flags = f" · Automatic check flag: {', '.join(c['flags'])}" if c["flags"] else ""
            st.markdown(
                f'<div class="claim {c["verdict"]}"><span class="v">{h(c["verdict"].replace("_", " ").upper())}</span>'
                f'{h(c["claim"])}{chip}<div class="sub">Confidence {c["confidence"]:.2f}'
                f'{" · " + h(detail) if detail else ""}{h(flags)}</div></div>', unsafe_allow_html=True)
        if res["dropped"]:
            with st.expander(f"{len(res['dropped'])} statements ignored (about the model's own knowledge, not the filing)"):
                for d in res["dropped"]:
                    st.markdown("- " + h(d), unsafe_allow_html=True)

        st.markdown('<div class="eyebrow" style="margin-top:16px">CORRECTED ANSWER</div>', unsafe_allow_html=True)
        if res["corrected_answer"]:
            st.markdown(f'<div class="corr">{h(res["corrected_answer"])}</div>'
                        f'<div class="sub">Status: {h(res["correction_status"])}. Built only from statements the filing supports.</div>',
                        unsafe_allow_html=True)
        elif res["label"] == "SUPPORTED":
            st.markdown('<div class="sub">Nothing to correct: every claim is supported by the filing.</div>', unsafe_allow_html=True)
        elif res["label"] == "NO CHECKABLE CLAIMS":
            st.markdown('<div class="sub">Nothing to correct.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="sub">Nothing in this answer could be verified, so there is no corrected version. '
                        f'Status: {h(res["correction_status"] or "n/a")}.</div>', unsafe_allow_html=True)

        if evidence:
            st.markdown('<div class="eyebrow" style="margin-top:16px">CITED SOURCES</div>', unsafe_allow_html=True)
            cards = "".join(
                f'<div class="fc"><b>{i + 1}</b> &nbsp;{h(e["verdict"].replace("_", " "))}<div>{h(e["text"][:70])}...</div>'
                f'<div class="bar"><i style="width:{max(5, min(100, int(e["score"] * 100)))}%"></i></div></div>'
                for i, e in enumerate(evidence[:4]))
            st.markdown(f'<div class="cards">{cards}</div>', unsafe_allow_html=True)
        with st.expander("Where the time went"):
            for key, label_ in (("split", "Splitting the answer into claims"), ("check", "Checking the claims"),
                                ("correct", "Correcting the wrong claims")):
                t = res["timing"][key]
                st.write(f"- {label_}: **{t['seconds']} s**, {t['calls']} model calls")

    st.markdown('<div class="eyebrow" style="margin-top:16px">TRY AN EXAMPLE</div>', unsafe_allow_html=True)
    b1, b2, _ = st.columns([1, 1, 2])
    b1.button("Load a wrong example", on_click=load_example, args=("bad",), use_container_width=True)
    b2.button("Load a correct example", on_click=load_example, args=("good",), use_container_width=True)
    i1, i2 = st.columns([6, 1.3])
    i1.text_area("Answer to check", key="answer", height=100, label_visibility="collapsed",
                 placeholder="Paste the AI answer to check...")
    i2.button("Check answer", type="primary", on_click=request_run, use_container_width=True)

# ------------------------------------------------------------------ RIGHT: evidence
with right.container(border=True):
    st.markdown('<div class="eyebrow">EVIDENCE</div>', unsafe_allow_html=True)
    if not evidence:
        st.markdown('<div class="empty">Passages from the filing appear here after a check.</div>', unsafe_allow_html=True)
    else:
        st.markdown("".join(
            f'<div class="ev"><b>{i + 1}</b><span>{h(e["text"][:80])}...</span><em>{e["score"]:.2f}</em></div>'
            for i, e in enumerate(evidence[:6])), unsafe_allow_html=True)
        st.markdown('<div class="eyebrow" style="margin-top:16px">DOCUMENT PREVIEW</div>', unsafe_allow_html=True)
        st.markdown('<div class="grid2">' + "".join(
            f'<div class="prev{" first" if i == 0 else ""}"><i>{i + 1}</i><br>{highlight(e["text"], e["quote"])}</div>'
            for i, e in enumerate(evidence[:4])) + "</div>", unsafe_allow_html=True)
