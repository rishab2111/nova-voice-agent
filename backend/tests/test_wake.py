import pytest

from app.voice.wake import WakeGate

gate = WakeGate("Nova", ["noah", "no va"])


@pytest.mark.parametrize(
    ("heard", "command"),
    [
        ("Hey Nova, what time is it?", "What time is it?"),
        ("nova open youtube", "Open youtube"),
        ("Okay Nova. Set a timer.", "Set a timer."),
        ("Hey Noah what's the weather", "What's the weather"),
        ("Hey, no va, play music", "Play music"),
        ("Hey Nova.", ""),
        ("Nova", ""),
    ],
)
def test_wake_phrase_is_stripped(heard, command):
    assert gate.strip(heard) == command


@pytest.mark.parametrize(
    "heard",
    ["What time is it?", "I told Nova about it", "Novak Djokovic won", "hey there friend", "Supernova"],
)
def test_no_wake_phrase(heard):
    assert gate.strip(heard) is None
