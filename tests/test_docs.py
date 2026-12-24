import numpy as np
import pytest

import docs
from evaluate import fuse, tokenize


def test_closest_passages_come_first(monkeypatch):
    chunks = [{"url": f"u{i}", "title": "Page", "text": "text"} for i in range(3)]
    index = docs.DocsIndex(chunks, np.eye(3, dtype=np.float32))
    monkeypatch.setattr(docs, "embed", lambda texts: np.array([[0.1, 0.9, 0.5]]))
    assert [r["url"] for r in index.search("q", top_n=2)] == ["u1", "u2"]


def test_fusion_prefers_items_found_by_both():
    assert fuse([[1, 2], [3, 2]])[0] == 2


def test_tokenizer_keeps_property_names_and_drops_filler():
    assert tokenize("How do I set spring.kafka.topic") == ["set", "spring.kafka.topic", "spring", "kafka", "topic"]


def test_chunks_cover_all_text_within_the_size_limit():
    words = [f"word{i}" for i in range(2000)]
    chunks = docs.chunk_text(" ".join(words))
    assert all(len(c) <= docs.CHUNK_CHARS for c in chunks)
    assert set(words) <= set(" ".join(chunks).split())
    assert docs.chunk_text("x" * 5000)  # no separators: must still finish


def test_page_text_excludes_navigation():
    page = docs.parse_page(
        '<article class="doc"><nav>Menu</nav><h1>Kafka</h1><p>Use it.</p>'
        '<ul><li><p>Point</p></li></ul><pre>a: 1\n  b: 2</pre></article>', "u")
    assert page["title"] == "Kafka"
    assert page["text"] == "Kafka\nUse it.\nPoint\na: 1\n  b: 2"


def test_failed_crawl_keeps_the_old_index(monkeypatch, tmp_path):
    (tmp_path / "index.npz").write_text("old")
    monkeypatch.setattr(docs, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(docs, "crawl", lambda log: [])
    with pytest.raises(RuntimeError):
        docs.build(log=lambda m: None)
    assert (tmp_path / "index.npz").read_text() == "old"


def test_index_round_trip(monkeypatch, tmp_path):
    monkeypatch.setattr(docs, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(docs, "crawl", lambda log: [{"url": "u", "title": "T", "text": "kafka topic"}])
    monkeypatch.setattr(docs, "embed", lambda texts: np.ones((len(texts), 4), dtype=np.float32))
    assert docs.build(log=lambda m: None) == 1
    assert docs.DocsIndex.load().search("kafka")[0]["url"] == "u"
