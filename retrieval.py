"""
Stage 1: document ingestion and retrieval.

    load_text()   -> raw text from .txt / .html / .pdf
    chunk_text()  -> list of Chunk (paragraph-based, with section headings)
    Index         -> embeds chunks, searches them

Embedding backends (chosen automatically):
    - sentence-transformers (BAAI/bge-small-en-v1.5)   <- use this for real runs
    - TF-IDF fallback (scikit-learn)                   <- works with no downloads

Vector search uses FAISS if installed, otherwise plain numpy.

CLI:  python retrieval.py data/sample_filing.txt "What was net profit?"
"""
from __future__ import annotations

import os
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge convention


# ------------------------------------------------------------------ loading
def _load_raw(path: str, keep_tables: bool = False) -> str:
    """keep_tables=False (default) drops tables: financial tables turn into rows of loose numbers
    that make poor search passages. Start with the narrative text; revisit tables later."""
    p = Path(path)
    ext = p.suffix.lower()

    if ext in (".htm", ".html"):
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(p.read_text(errors="ignore"), "html.parser")
        junk = list(soup(["script", "style"]))
        if not keep_tables:
            junk += soup.find_all("table")
        junk += soup.find_all(lambda t: t.name and t.name.lower().startswith("ix:header"))  # hidden XBRL data
        junk += soup.find_all(style=re.compile(r"display\s*:\s*none", re.I))               # hidden elements
        for tag in junk:
            if not getattr(tag, "decomposed", False):
                tag.decompose()
        blocks = ["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6"]
        # keep only innermost blocks so nested divs don't duplicate text
        leaves = [el for el in soup.find_all(blocks) if not el.find(blocks)]
        texts = (el.get_text(" ", strip=True).replace("\xa0", " ") for el in leaves)
        text = "\n\n".join(t for t in texts if t.strip())
        # inline-XBRL splits numbers across tags, which leaves "$ 3.2 billion" and "39 %"; glue them back
        text = re.sub(r"\$\s+(?=\d)", "$", text)
        text = re.sub(r"(?<=\d)\s+%", "%", text)
        text = re.sub(r"[ \t]+([.,;:])", r"\1", text)      # "months ." -> "months."
        return text

    if ext == ".pdf":
        import pdfplumber

        with pdfplumber.open(p) as pdf:
            return "\n".join((page.extract_text() or "") for page in pdf.pages)

    return p.read_text(errors="ignore")


_PERIOD = re.compile(r"\b(quarterly period|fiscal year) ended\s+([A-Z][a-z]+ \d{1,2}, \d{4})")


def load_text(path: str, keep_tables: bool = False) -> str:
    text = _load_raw(path, keep_tables)
    m = _PERIOD.search(text)
    if m:
        # on a 10-Q cover page the date is a short line, which the chunker would mistake for a heading and lose
        text = f"This report covers the {m.group(1)} ended {m.group(2)}.\n\n" + text
    return text


# ----------------------------------------------------------------- chunking
@dataclass
class Chunk:
    id: int
    text: str
    section: str
    source: str

    @property
    def embed_text(self) -> str:
        # the section heading gives the embedding extra context ("Revenue", "Outlook"...)
        return f"{self.section}. {self.text}" if self.section else self.text


_BOILERPLATE = {"table of contents", "index", "(unaudited)", "unaudited"}


def _is_noise(para: str) -> bool:
    """Page numbers, lone separators and 'Table of Contents' lines carry no facts."""
    return bool(re.fullmatch(r"[\d\s.\-\u2013\u2014|/()]+", para)) or para.lower() in _BOILERPLATE


def _split_long(sentence: str, max_words: int) -> list[str]:
    """A 'sentence' with no full stop (e.g. flattened table text) can be huge; cut it into word windows."""
    words = sentence.split()
    if len(words) <= int(max_words * 1.5):
        return [sentence]
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def _is_heading(para: str) -> bool:
    return len(para.split()) <= 10 and not para.endswith((".", "!", "?", ":"))


def _split_sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+(?=[A-Z$\d])", text)


def chunk_text(text: str, source: str = "doc", max_words: int = 120, overlap_sentences: int = 1) -> list[Chunk]:
    """One chunk per paragraph; long paragraphs are split into sentence windows with overlap."""
    chunks: list[Chunk] = []
    section = ""

    def add(sentences):
        chunks.append(Chunk(len(chunks), " ".join(sentences), section, source))

    for raw in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s*\n\s*", " ", raw).strip()
        if not para or _is_noise(para):
            continue
        if _is_heading(para):
            section = para
            continue

        window: list[str] = []
        count = 0
        pieces = [piece for s_ in _split_sentences(para) for piece in _split_long(s_, max_words)]
        for sent in pieces:
            n = len(sent.split())
            if window and count + n > max_words:
                add(window)
                window = window[-overlap_sentences:] if overlap_sentences else []
                count = sum(len(s.split()) for s in window)
            window.append(sent)
            count += n
        if window:
            add(window)
    return chunks


# --------------------------------------------------------------- embedders
class TfidfEmbedder:
    name = "tfidf (fallback)"

    def fit(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit(texts)

    def encode(self, texts, is_query=False):
        return self.vec.transform(texts).toarray().astype("float32")  # rows are L2-normalised


class SentenceTransformerEmbedder:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.is_bge = "bge" in model_name
        self.name = f"sentence-transformers ({model_name})"

    def fit(self, texts):
        pass  # pretrained, nothing to fit

    def encode(self, texts, is_query=False):
        if is_query and self.is_bge:
            texts = [QUERY_PREFIX + t for t in texts]
        return self.model.encode(texts, normalize_embeddings=True).astype("float32")


def get_embedder(kind: str = "auto"):
    if kind in ("auto", "sbert"):
        try:
            return SentenceTransformerEmbedder()
        except ImportError:
            if kind == "sbert":
                raise
    return TfidfEmbedder()


# -------------------------------------------------------------------- index
class Index:
    """Searches the chunks of one document.

    hybrid=True (default) combines two searches and merges them with reciprocal rank fusion:
      - embeddings: finds passages with the same MEANING ("buying back stock" ~ "repurchased shares")
      - TF-IDF:     finds passages with the same exact WORDS and NUMBERS ("$56.6 billion", "H20")
    Set the environment variable HALLUC_RETRIEVAL=dense to use embeddings only.
    """

    RRF_K = 60

    def __init__(self, chunks: list[Chunk], embedder=None, hybrid: bool = True):
        self.chunks = chunks
        self.embedder = embedder or get_embedder()
        texts = [c.embed_text for c in chunks]
        self.embedder.fit(texts)
        self.matrix = self.embedder.encode(texts)

        self.sparse = None
        if hybrid and not isinstance(self.embedder, TfidfEmbedder):
            self.sparse = TfidfEmbedder()
            self.sparse.fit(texts)
            self.sparse_matrix = self.sparse.encode(texts)
        self.name = self.embedder.name + (" + TF-IDF (hybrid)" if self.sparse else "")
        self._lock = threading.Lock()      # the embedding model is not guaranteed thread-safe: searches take turns

        self._faiss = None
        if self.sparse is None:
            try:
                import faiss

                self._faiss = faiss.IndexFlatIP(self.matrix.shape[1])
                self._faiss.add(self.matrix)
            except ImportError:
                pass

    @classmethod
    def from_file(cls, path: str, embedder=None, **chunk_kwargs) -> "Index":
        chunks = chunk_text(load_text(path), source=Path(path).name, **chunk_kwargs)
        hybrid = os.environ.get("HALLUC_RETRIEVAL", "hybrid").lower() != "dense"
        return cls(chunks, embedder, hybrid=hybrid)

    @classmethod
    def _fuse(cls, dense, sparse, k):
        """Reciprocal rank fusion of the two searches, with a guard: the single best result of each
        search always stays in the results, even if the other search ranks it low. (Without the guard a
        passage that only ONE search likes, e.g. a paraphrase the word search cannot see, can be pushed out.)"""
        rank_d = np.argsort(np.argsort(-dense))        # 0 = best
        rank_s = np.argsort(np.argsort(-sparse))
        fused = 1.0 / (cls.RRF_K + rank_d + 1) + 1.0 / (cls.RRF_K + rank_s + 1)
        top = [int(i) for i in np.argsort(-fused)[:k]]
        pins = list(dict.fromkeys([int(np.argmax(dense)), int(np.argmax(sparse))]))
        missing = [p for p in pins if p not in top]
        # free slots: from the end, never position 0 (the overall best) and never a slot holding a pinned item
        free = [pos for pos in range(len(top) - 1, 0, -1) if top[pos] not in pins]
        for p, pos in zip(missing, free):
            top[pos] = p
        top.sort(key=lambda i: -fused[i])
        return fused, top

    def search(self, query: str, k: int = 3) -> list[tuple[float, Chunk]]:
        with self._lock:
            return self._search(query, k)

    def _search(self, query: str, k: int) -> list[tuple[float, Chunk]]:
        q = self.embedder.encode([query], is_query=True)
        k = min(k, len(self.chunks))
        if self.sparse is not None:
            dense = self.matrix @ q[0]
            sparse = self.sparse_matrix @ self.sparse.encode([query])[0]
            fused, top = self._fuse(dense, sparse, k)
            return [(float(fused[i]), self.chunks[i]) for i in top]
        if self._faiss is not None:
            scores, ids = self._faiss.search(q, k)
            return [(float(s_), self.chunks[i]) for s_, i in zip(scores[0], ids[0])]
        sims = self.matrix @ q[0]
        top = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.chunks[i]) for i in top]


# ---------------------------------------------------------------------- CLI
if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit('usage: python retrieval.py <filing> "<question>"')
    index = Index.from_file(sys.argv[1])
    print(f"backend: {index.name} | {len(index.chunks)} chunks\n")
    for score, c in index.search(sys.argv[2], k=3):
        print(f"[{score:.3f}] ({c.section}) {c.text}\n")
