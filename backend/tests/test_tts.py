"""Speech synthesis."""


async def test_cancelling_a_clip_stops_its_inference():
    import asyncio
    import threading
    import time

    from app.config import Settings
    from app.voice.tts import AbortableSession, KokoroTTS

    started, stopped = threading.Event(), threading.Event()

    class SlowSession:
        def run(self, names, inputs, options):
            started.set()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if options.terminate:
                    stopped.set()
                    raise RuntimeError("terminated")
                time.sleep(0.005)

    class FakeKokoro:
        def create(self, text, **kwargs):
            return tts._session.run(None, {})

    tts = KokoroTTS(Settings())
    tts._session = AbortableSession(SlowSession())
    tts._k = FakeKokoro()
    clip = asyncio.create_task(tts.synthesize("A long sentence."))
    assert await asyncio.to_thread(started.wait, 2)
    clip.cancel()
    assert await asyncio.to_thread(stopped.wait, 2)
