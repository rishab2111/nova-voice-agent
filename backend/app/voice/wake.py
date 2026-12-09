"""Wake-phrase gate on top of the STT transcript.

Instead of a separate always-on keyword model, NOVA reuses the Whisper pass it
already runs for every utterance: an utterance only becomes a command if it
starts with the assistant's name ("Hey Nova, ...", "Nova ...", "Okay Nova").
This works for any custom name with no training, costs zero extra latency, and
tolerates common mis-hearings via aliases.
"""

import re


class WakeGate:
    def __init__(self, name: str, aliases: list[str]):
        names = sorted({name.lower(), *[a.lower() for a in aliases]}, key=len, reverse=True)
        alt = "|".join(r"\s+".join(map(re.escape, n.split())) for n in names)
        self._re = re.compile(rf"^\W*(?:(?:hey|hi|hello|ok|okay|yo|hey there)\W+)?(?:{alt})\b[\W]*", re.I)

    def strip(self, text: str) -> str | None:
        """Return the command after the wake phrase ('' if only the name was said), or None if absent."""
        m = self._re.match(text)
        if not m:
            return None
        rest = text[m.end() :].strip()
        return rest[:1].upper() + rest[1:] if rest else ""
