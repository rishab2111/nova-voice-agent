import pytest

from app.memory import MemoryStore
from app.power import disable_background_throttling

disable_background_throttling()  # on battery, Windows otherwise runs the suite several times slower


@pytest.fixture(autouse=True)
def close_memory_stores(monkeypatch):
    """Close every database a test opens, so real leaks aren't lost among harmless warnings."""
    opened = []
    init = MemoryStore.__init__

    def tracked(self, *args, **kwargs):
        init(self, *args, **kwargs)
        opened.append(self)

    monkeypatch.setattr(MemoryStore, "__init__", tracked)
    yield
    for store in opened:
        store.close()
