"""Screen capture for "what's on my screen?".

mss grabs the framebuffer (~30-90 ms), Pillow downsizes to a long edge the
model can read without paying for every pixel (vision tokens scale with area,
roughly one per 28x28 patch), and the result is JPEG-encoded for a small
upload. Screenshots are never written to disk.
"""

import base64
import io
import logging
import sys
import time
from dataclasses import dataclass
from typing import Literal

from PIL import Image

log = logging.getLogger(__name__)

Target = Literal["screen", "window"]


@dataclass
class Capture:
    jpeg: bytes
    width: int
    height: int
    source: str  # "screen 1 of 2" or the active window's title
    capture_ms: float
    encode_ms: float
    thumbnail: str  # small data: URL for the UI ("what NOVA saw")

    @property
    def approx_tokens(self) -> int:
        return round(self.width * self.height / 784)

    def image_block(self) -> dict:
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.b64encode(self.jpeg).decode(),
            },
        }


def _active_window() -> tuple[tuple[int, int, int, int], str] | None:
    """(left, top, right, bottom) and title of the foreground window. Windows only."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    try:
        user32.SetProcessDPIAware()  # physical pixels, matching mss
    except Exception:  # pragma: no cover
        pass
    hwnd = user32.GetForegroundWindow()
    if not hwnd or user32.IsIconic(hwnd):
        return None
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return (rect.left, rect.top, rect.right, rect.bottom), buf.value or "active window"


def grab(target: Target = "screen", monitor: int = 1) -> tuple[Image.Image, str]:
    import mss

    with mss.MSS() as sct:
        monitors = sct.monitors  # [0] = all monitors combined, [1..] = each monitor
        if target == "window" and (win := _active_window()):
            (left, top, right, bottom), title = win
            v = monitors[0]  # clip to the visible desktop
            left, top = max(left, v["left"]), max(top, v["top"])
            right, bottom = min(right, v["left"] + v["width"]), min(bottom, v["top"] + v["height"])
            if right - left > 50 and bottom - top > 50:
                shot = sct.grab({"left": left, "top": top, "width": right - left, "height": bottom - top})
                return Image.frombytes("RGB", shot.size, shot.rgb), f"window '{title}'"
        index = monitor if 1 <= monitor < len(monitors) else 1
        shot = sct.grab(monitors[index])
        return Image.frombytes("RGB", shot.size, shot.rgb), f"screen {index} of {len(monitors) - 1}"


def encode(img: Image.Image, max_edge: int, quality: int = 85) -> tuple[bytes, int, int]:
    if max(img.size) > max_edge:
        scale = max_edge / max(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), img.width, img.height


def thumbnail(img: Image.Image, edge: int = 360) -> str:
    small = img.copy()
    small.thumbnail((edge, edge))
    buf = io.BytesIO()
    small.convert("RGB").save(buf, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def capture(target: Target = "screen", monitor: int = 1, max_edge: int = 1920) -> Capture:
    """Blocking: run it in a thread."""
    t0 = time.perf_counter()
    img, source = grab(target, monitor)
    t1 = time.perf_counter()
    jpeg, w, h = encode(img, max_edge)
    thumb = thumbnail(img)
    t2 = time.perf_counter()
    return Capture(jpeg, w, h, source, (t1 - t0) * 1000, (t2 - t1) * 1000, thumb)
