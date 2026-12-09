from app.voice.chunker import SentenceChunker, clean_for_speech


def stream(chunker: SentenceChunker, text: str, step: int = 3) -> list[str]:
    out: list[str] = []
    for i in range(0, len(text), step):
        out += chunker.feed(text[i : i + step])
    return out + chunker.flush()


def test_first_chunk_breaks_early_on_clause():
    c = SentenceChunker()
    chunks = stream(c, "Sure thing, opening YouTube for you right now, it should appear in a second. Enjoy!")
    assert chunks[0] == "Sure thing, opening YouTube for you right now,"
    assert "".join(chunks).replace(" ", "") == (
        "Sure thing, opening YouTube for you right now, it should appear in a second. Enjoy!"
    ).replace(" ", "")


def test_short_first_sentence_is_emitted_immediately():
    c = SentenceChunker()
    assert c.feed("Done. ") == ["Done."]


def test_later_short_sentences_are_merged():
    c = SentenceChunker()
    c.feed("This is the first sentence of the answer. ")
    out = c.feed("Yes. No. ") + c.feed("And this one is long enough to stand alone. ")
    assert out == ["Yes. No. And this one is long enough to stand alone."]


def test_decimals_do_not_split():
    c = SentenceChunker()
    assert stream(c, "The temperature is 23.5 degrees right now in the city.") == [
        "The temperature is 23.5 degrees right now in the city."
    ]


def test_long_unpunctuated_text_is_split():
    c = SentenceChunker(max_chars=50)
    chunks = stream(c, "word " * 40)
    assert len(chunks) > 1 and all(len(ch) <= 50 for ch in chunks)


def test_markdown_is_stripped():
    assert clean_for_speech("**Bold** and `code` and [a link](https://x.com)") == "Bold and code and a link"
    assert clean_for_speech("see https://example.com/page now") == "see the link now"
