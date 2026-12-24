"""
docs.py — Local search over the official Spring Boot documentation.

Build the index once:   python docs.py build
Try a search:           python docs.py search "how do I configure a datasource"

Search is by meaning (embeddings). evaluate.py compares it with keyword and
hybrid search, which found the right page less often on these docs.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional
from urllib.parse import urljoin

import numpy as np
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "mxbai-embed-large")
INDEX_DIR = Path(__file__).resolve().parent / "docs_index"

DOCS_ROOT = "https://docs.spring.io/spring-boot/"
START_PAGE = DOCS_ROOT + "reference/web/servlet.html"
PAGE_PATTERN = re.compile(r"^https://docs\.spring\.io/spring-boot/(reference|how-to)/[\w/-]+\.html$")
CRAWL_DELAY = 1.0  # docs.spring.io/robots.txt asks for one second between requests
HEADERS = {"User-Agent": "java-agent-docs-indexer/1.0"}

CHUNK_CHARS = 1000  # characters, kept under the embedding model's 512-token limit
OVERLAP_CHARS = 150
# mxbai-embed-large expects this in front of queries (not documents)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# ── Text helpers ──────────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> List[str]:
    """Split on line breaks (or spaces) where possible, with some overlap."""
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for separator in ("\n", " "):
                cut = text.rfind(separator, start + size // 2, end)
                if cut != -1:
                    end = cut
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def parse_page(html: str, url: str) -> Optional[dict]:
    soup = BeautifulSoup(html, "lxml")
    article = soup.find("article", class_="doc")
    if article is None:
        return None
    title = article.find("h1")
    title_text = title.get_text(" ", strip=True) if title else url
    for tag in article.select("nav, script, style, .breadcrumbs-container, .tablist, .pagination"):
        tag.decompose()
    lines = []
    for block in article.find_all(["h1", "h2", "h3", "h4", "p", "pre", "li", "td"]):
        # Skip wrappers whose own paragraphs are visited separately
        if block.name in ("li", "td") and block.find(["p", "pre"]):
            continue
        text = block.get_text() if block.name == "pre" else " ".join(block.get_text().split())
        if text.strip():
            lines.append(text.strip())
    return {"url": url, "title": title_text, "text": "\n".join(lines)}


# ── Embeddings ────────────────────────────────────────────────────────────────

def embed(texts: List[str]) -> np.ndarray:
    """Return one unit-length vector per text."""
    resp = requests.post(
        f"{BASE_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=(5, 120),
    )
    resp.raise_for_status()
    vectors = np.asarray(resp.json()["embeddings"], dtype=np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


# ── Build ─────────────────────────────────────────────────────────────────────

def crawl(log: Callable[[str], None] = print) -> List[dict]:
    session = requests.Session()
    session.headers.update(HEADERS)
    first = session.get(START_PAGE, timeout=(5, 20))
    first.raise_for_status()
    urls: List[str] = []
    for a in BeautifulSoup(first.content, "lxml").find_all("a", href=True):
        url = urljoin(START_PAGE, a["href"]).split("#")[0]
        if PAGE_PATTERN.match(url) and url not in urls:
            urls.append(url)

    pages = []
    for number, url in enumerate(urls, 1):
        time.sleep(CRAWL_DELAY)
        try:
            resp = session.get(url, timeout=(5, 20))
            resp.raise_for_status()
            page = parse_page(resp.content, url)
        except requests.RequestException as exc:
            log(f"Skipped {url}: {exc}")
            continue
        if page and len(page["text"]) > 200:
            pages.append(page)
        if number % 20 == 0:
            log(f"Read {number}/{len(urls)} pages")
    return pages


def build(log: Callable[[str], None] = print) -> int:
    pages = crawl(log)
    if not pages:
        raise RuntimeError("No documentation pages could be read; the old index was kept.")
    chunks = [
        {"url": p["url"], "title": p["title"], "text": piece}
        for p in pages
        for piece in chunk_text(p["text"])
    ]
    log(f"Embedding {len(chunks)} passages from {len(pages)} pages…")
    vectors = np.vstack([
        embed([f"{c['title']}\n{c['text']}" for c in chunks[i:i + 32]])
        for i in range(0, len(chunks), 32)
    ])
    # One file, replaced in one step, so a failed build never damages the old index
    INDEX_DIR.mkdir(exist_ok=True)
    temp = INDEX_DIR / "index.tmp.npz"
    np.savez_compressed(temp, vectors=vectors, chunks=json.dumps(chunks), model=EMBED_MODEL)
    os.replace(temp, INDEX_DIR / "index.npz")
    return len(chunks)


# ── Search ────────────────────────────────────────────────────────────────────

class DocsIndex:
    def __init__(self, chunks: List[dict], vectors: np.ndarray) -> None:
        self.chunks = chunks
        self.vectors = vectors

    @classmethod
    def load(cls) -> "DocsIndex":
        path = INDEX_DIR / "index.npz"
        if not path.exists():
            raise FileNotFoundError("Documentation index not built. Run: python docs.py build")
        with np.load(path) as data:
            if str(data["model"]) != EMBED_MODEL:
                raise ValueError("EMBED_MODEL changed. Rebuild with: python docs.py build")
            return cls(json.loads(str(data["chunks"])), data["vectors"])

    def rank(self, query: str, limit: int) -> List[int]:
        """Positions of the closest passages, best first."""
        scores = self.vectors @ embed([QUERY_PREFIX + query])[0]
        return [int(i) for i in np.argsort(-scores)[:limit]]

    def search(self, query: str, top_n: int = 5) -> List[dict]:
        return [self.chunks[i] for i in self.rank(query, top_n)]


def format_results(results: List[dict]) -> str:
    return "\n\n---\n\n".join(
        f"[{i}] {r['title']}\nSource: {r['url']}\n{r['text']}" for i, r in enumerate(results, 1)
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        print(f"Done: {build()} passages indexed.")
    elif len(sys.argv) > 2 and sys.argv[1] == "search":
        print(format_results(DocsIndex.load().search(" ".join(sys.argv[2:]))))
    else:
        sys.exit(__doc__)
