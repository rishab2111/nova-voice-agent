import pytest

from app.agent.tools import ToolContext, registry
from app.memory import HashEmbedder, MemoryStore
from app.memory.ingest import chunk_text, extract_text
from app.memory.store import _fts_query


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "m.db", HashEmbedder())


async def test_add_search_and_persist(tmp_path):
    s = MemoryStore(tmp_path / "m.db", HashEmbedder())
    await s.add(["The user's exam is on Friday", "The user likes lo-fi music"], kind="memory", source="chat")
    hits = await s.search("when is my exam", k=1)
    assert hits[0].text == "The user's exam is on Friday"
    # Reopen: index is rebuilt from SQLite
    s2 = MemoryStore(tmp_path / "m.db", HashEmbedder())
    assert len(s2) == 2
    assert (await s2.search("music", k=1))[0].text == "The user likes lo-fi music"


async def test_bm25_finds_exact_rare_token(store):
    await store.add([f"Generic filler sentence number {i} about nothing" for i in range(50)], "doc", "a.txt")
    await store.add(["Invoice INV-90731 was paid on 3 March"], "doc", "b.txt")
    hits = await store.search("INV-90731", k=3)
    assert hits[0].source == "b.txt"


async def test_kind_filter_and_delete_by_source(store):
    await store.add(["Project Falcon deadline is June"], "doc", "plan.md")
    await store.add(["The user's favourite project is Falcon"], "memory", "chat")
    assert all(h.kind == "doc" for h in await store.search("Falcon", kind="doc"))
    assert await store.delete(kind="doc", source="plan.md") == 1
    assert store.list_documents() == []
    assert len(store.list_memories()) == 1


async def test_delete_respects_kind(store):
    [doc_id] = await store.add(["chunk"], "doc", "x.txt")
    assert await store.delete(item_id=doc_id, kind="memory") == 0
    assert len(store) == 1


async def test_empty_store_and_query(store):
    assert await store.search("anything") == []
    await store.add(["x"], "memory", "chat")
    assert await store.search("   ") == []


def test_fts_query_is_safe():
    assert _fts_query('what is "my" exam; DROP TABLE items') == '"exam" OR "drop" OR "table" OR "items"'
    assert _fts_query("?!") == ""


def test_chunking_respects_size_and_overlaps():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    chunks = chunk_text(text, size=500, overlap=80)
    assert len(chunks) > 5
    assert all(len(c) <= 500 + 80 for c in chunks)
    assert chunks[1].split()[0] in chunks[0]  # overlap carries context forward


def test_extract_text_types():
    assert extract_text("a.md", b"# Title\nbody") == "# Title\nbody"
    assert "hello" in extract_text("p.html", b"<html><script>x()</script><p>hello</p></html>")
    assert "x()" not in extract_text("p.html", b"<script>x()</script><p>hi</p>")
    with pytest.raises(ValueError):
        extract_text("a.exe", b"MZ")


async def test_memory_tools(store, tmp_path):
    async def notify(_):
        pass

    ctx = ToolContext(data_dir=tmp_path, notify=notify, memory=store)
    text, err = await registry.run("remember", {"fact": "The user's sister is called Asha"}, ctx)
    assert not err and "memory #" in text
    text, _ = await registry.run("remember", {"fact": "The user's sister is called Asha"}, ctx)
    assert "Already remembered" in text
    text, _ = await registry.run("search_memory", {"query": "sister", "scope": "memories"}, ctx)
    assert "Asha" in text
    mem_id = store.list_memories()[0]["id"]
    text, _ = await registry.run("forget_memory", {"memory_id": mem_id}, ctx)
    assert text == "Forgotten." and store.list_memories() == []


async def test_hits_report_keyword_agreement(store):
    await store.add(["Arjun owns the database layer"], "doc", "notes.md")
    await store.add(["Totally unrelated sentence about cooking pasta"], "doc", "food.md")
    hits = await store.search("who owns the database", k=2)
    assert hits[0].source == "notes.md" and hits[0].lexical


def test_damaged_pdf_is_a_clear_error():
    with pytest.raises(ValueError, match="damaged or password-protected"):
        extract_text("broken.pdf", b"%PDF-1.4 not really a pdf")
