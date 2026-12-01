"""
FinGuard AI - local web server for the UI.

    python server.py

Then open http://localhost:8000 (it opens by itself). Needs NVIDIA_API_KEY set in the same terminal.
Uses only the Python standard library plus your existing project files.
"""
import glob
import json
import os
import re
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import llm
from pipeline import check_answer, load_index

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
UPLOADS = DATA / "uploads"
PORT = int(os.environ.get("PORT", "8000"))
INDEXES, JOBS = {}, {}
LOCK = threading.Lock()          # one model run at a time (the free API is rate limited)
INDEX_LOCK = threading.Lock()
EXTS = (".htm", ".html", ".txt", ".pdf")

DEFAULT_MODELS = list(llm.MODELS)
FAST = "poolside/laguna-xs-2.1"
MODEL_SETS = {"ultra": DEFAULT_MODELS, "fast": [FAST] + [m for m in DEFAULT_MODELS if m != FAST]}


def safe(e):
    return f"{type(e).__name__}: {str(e).replace(str(ROOT), '.')}"


def list_files():
    out = []
    for folder, uploaded in ((DATA, False), (UPLOADS, True)):
        for p in sorted(glob.glob(str(folder / "*"))):
            if p.lower().endswith(EXTS) and os.path.isfile(p):
                st = os.stat(p)
                out.append({"name": os.path.basename(p), "path": p, "kb": max(1, st.st_size // 1024),
                            "uploaded": uploaded, "mtime": int(st.st_mtime), "type": p.rsplit(".", 1)[-1].lower()})
    return out


def find_file(name):
    return next((f for f in list_files() if f["name"] == name), None)


def get_index(path):
    with INDEX_LOCK:
        if path not in INDEXES:
            INDEXES[path] = load_index(path)
        return INDEXES[path]


def run_job(jid, filing, question, answer, company, model):
    job = JOBS[jid]
    try:
        if not os.environ.get("NVIDIA_API_KEY"):
            raise RuntimeError("NVIDIA_API_KEY is not set in the terminal that started server.py. "
                               "Stop the server, set the key, and start it again.")
        f = find_file(filing)
        if not f:
            raise RuntimeError("Filing not found in the data folder.")

        def progress(done, total, message):
            job.update(done=done, total=total, message=message)

        job.update(message="Reading and indexing the filing (first time only)...")
        index = get_index(f["path"])
        job.update(message="Waiting for the model...")
        with LOCK:
            llm.MODELS[:] = MODEL_SETS.get(model, DEFAULT_MODELS)
            result = check_answer(index, question, answer, company or "the company", progress=progress)
        job.update(status="done", result=result)
    except Exception as e:  # shown in the page
        job.update(status="error", error=safe(e))


def doc_page(name, q, page):
    f = find_file(name)
    if not f:
        raise RuntimeError("Filing not found.")
    index = get_index(f["path"])
    chunks = index.chunks
    if q:
        hits = index.search(q, k=12)
        items = [{"id": c.id, "section": c.section, "text": c.text, "score": round(s, 3)} for s, c in hits]
        return {"total": len(chunks), "items": items, "page": 0, "pages": 1, "query": q}
    size = 12
    pages = max(1, -(-len(chunks) // size))
    page = max(0, min(page, pages - 1))
    items = [{"id": c.id, "section": c.section, "text": c.text} for c in chunks[page * size:(page + 1) * size]]
    return {"total": len(chunks), "items": items, "page": page, "pages": pages, "query": ""}


def eval_summary(path, label):
    rows = json.load(open(path, encoding="utf-8"))
    bad = [r for r in rows if r["gold"] != "supported"]
    good = [r for r in rows if r["gold"] == "supported"]
    flagged = [r for r in rows if r["pred"] != "supported"]
    cats = {}
    for r in rows:
        c = cats.setdefault(r.get("category", "other"), {"n": 0, "right": 0})
        c["n"] += 1
        c["right"] += r["gold"] == r["pred"]
    return {"label": label, "n": len(rows), "exact": sum(r["gold"] == r["pred"] for r in rows),
            "bad": len(bad), "caught": sum(r["pred"] != "supported" for r in bad),
            "good": len(good), "false_alarms": sum(r["pred"] != "supported" for r in good),
            "flagged": len(flagged), "flagged_bad": sum(r["gold"] != "supported" for r in flagged), "categories": cats}


def stats():
    out = {"evals": [], "real": None}
    for fn, label in (("eval_results.json", "ACME (controlled)"), ("eval_nvda.json", "NVIDIA, Ultra"),
                      ("eval_nvda_laguna.json", "NVIDIA, Laguna")):
        if (DATA / fn).exists():
            try:
                out["evals"].append(eval_summary(DATA / fn, label))
            except Exception:
                pass
    p = DATA / "real_results.json"
    if p.exists():
        try:
            rows = json.load(open(p, encoding="utf-8"))
            real = {}
            for r in rows:
                m = real.setdefault(r.get("mode", "?"), {"n": 0, "labels": {}, "hits": 0})
                m["n"] += 1
                m["labels"][r["label"]] = m["labels"].get(r["label"], 0) + 1
                m["hits"] += bool(r.get("retrieval_hit"))
            out["real"] = real
        except Exception:
            pass
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text") else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def host_ok(self):
        # blocks DNS-rebinding: only requests addressed to localhost on this port are served
        return (self.headers.get("Host") or "").lower() in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")

    def post_ok(self):
        # blocks other websites from calling the API: they cannot add the X-FG header or fake the Origin
        origin = self.headers.get("Origin")
        return (self.host_ok() and self.headers.get("X-FG") == "1"
                and (origin is None or origin.lower() in (f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}")))

    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_GET(self):
        if not self.host_ok():
            return self.send(403, {"error": "Forbidden"})
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self.send(200, (ROOT / "ui" / "index.html").read_bytes(), "text/html")
            if u.path == "/api/sources":
                return self.send(200, {"files": [{k: v for k, v in f.items() if k != "path"} for f in list_files()]})
            if u.path == "/api/job":
                job = JOBS.get(q.get("id", ""))
                return self.send(200, job) if job else self.send(404, {"status": "error", "error": "Unknown job."})
            if u.path == "/api/doc":
                return self.send(200, doc_page(q.get("filing", ""), q.get("q", "").strip(), int(q.get("page", 0))))
            if u.path == "/api/stats":
                return self.send(200, stats())
        except Exception as e:
            return self.send(200, {"error": safe(e)})
        self.send(404, {"error": "Not found"})

    def do_POST(self):
        if not self.post_ok():
            return self.send(403, {"error": "Forbidden"})
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/check":
                b = json.loads(self.body() or b"{}")
                if not str(b.get("answer", "")).strip():
                    return self.send(400, {"error": "Paste an answer to check first."})
                if len(str(b["answer"])) > 20000 or len(str(b.get("question", ""))) > 1000 or len(str(b.get("company", ""))) > 100:
                    return self.send(400, {"error": "Answer, question or company name is too long."})
                if len(JOBS) > 100:
                    for k in [k for k, j in JOBS.items() if j["status"] != "running"][:50]:
                        JOBS.pop(k, None)
                jid = uuid.uuid4().hex[:10]
                JOBS[jid] = {"id": jid, "status": "running", "done": 0, "total": 1, "message": "Starting...", "t": time.time()}
                threading.Thread(target=run_job, daemon=True, args=(
                    jid, b.get("filing", ""), b.get("question", ""), b["answer"], b.get("company", ""), b.get("model", "ultra"))).start()
                return self.send(200, {"id": jid})
            if u.path == "/api/generate":      # let the model answer WITHOUT the filing, so it can be verified
                b = json.loads(self.body() or b"{}")
                if not os.environ.get("NVIDIA_API_KEY"):
                    return self.send(200, {"error": "NVIDIA_API_KEY is not set in the terminal that started server.py."})
                question = str(b.get("question", "")).strip()[:1000]
                if not question:
                    return self.send(200, {"error": "Type a question in the top bar first."})
                prompt = (f"{question}\n\nAnswer in 1-3 sentences with specific figures. "
                          "Be direct and confident; do not say you lack information.")
                with LOCK:
                    text, model = llm.ask(prompt, system="You are a financial analyst assistant.",
                                          models=MODEL_SETS.get(b.get("model", "ultra"), DEFAULT_MODELS))
                return self.send(200, {"answer": text.strip(), "model": model})
            if u.path == "/api/upload":
                name = re.sub(r"[^A-Za-z0-9._ -]", "_", os.path.basename(q.get("name", "upload.txt"))).strip() or "upload.txt"
                if not name.lower().endswith(EXTS):
                    return self.send(200, {"error": "Use a .htm, .html, .txt or .pdf file."})
                data = self.body()
                if len(data) > 60 * 1024 * 1024:
                    return self.send(200, {"error": "File is larger than 60 MB."})
                UPLOADS.mkdir(parents=True, exist_ok=True)
                (UPLOADS / name).write_bytes(data)
                INDEXES.pop(str(UPLOADS / name), None)
                return self.send(200, {"name": name})
            if u.path == "/api/remove":
                b = json.loads(self.body() or b"{}")
                f = find_file(b.get("name", ""))
                if not f or not f["uploaded"]:
                    return self.send(200, {"error": "Only files you uploaded can be removed."})
                os.remove(f["path"])
                INDEXES.pop(f["path"], None)
                return self.send(200, {"ok": True})
        except Exception as e:
            return self.send(200, {"error": safe(e)})
        self.send(404, {"error": "Not found"})


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"FinGuard AI running at http://localhost:{PORT}  (Ctrl+C to stop)")
    threading.Timer(1.0, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
