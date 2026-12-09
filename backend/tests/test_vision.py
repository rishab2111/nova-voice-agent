"""Vision: screenshot encoding, the look_at_screen tool, and image tool results (no display needed)."""

import base64
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from app.agent.agent import tool_result_block
from app.agent.tools import ToolContext, ToolOutput, registry, vision_tools
from app.config import Settings
from app.integrations.mcp_client import _result
from app.vision import screen


def fake_capture(target="screen", monitor=1, max_edge=1920):
    img = Image.new("RGB", (2560, 1600), (30, 30, 30))
    jpeg, w, h = screen.encode(img, max_edge)
    return screen.Capture(jpeg, w, h, f"screen {monitor} of 1", 40.0, 60.0, screen.thumbnail(img))


@pytest.fixture
def ctx(tmp_path):
    async def notify(_):
        pass

    return ToolContext(data_dir=tmp_path, notify=notify)


def test_encode_downsizes_to_max_edge_and_keeps_aspect():
    img = Image.new("RGB", (2560, 1600), "white")
    jpeg, w, h = screen.encode(img, 1280)
    assert (w, h) == (1280, 800)
    assert Image.open(io.BytesIO(jpeg)).format == "JPEG"
    small = Image.new("RGB", (800, 600))
    assert screen.encode(small, 1920)[1:] == (800, 600)  # never upscales


def test_thumbnail_is_a_small_data_url():
    url = screen.thumbnail(Image.new("RGB", (2560, 1600)))
    assert url.startswith("data:image/jpeg;base64,")
    thumb = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert max(thumb.size) <= 360


async def test_look_at_screen_returns_an_image_for_claude(monkeypatch, ctx):
    monkeypatch.setattr(vision_tools.screen, "capture", fake_capture)
    out, is_error = await registry.run("look_at_screen", {"target": "screen", "monitor": 1}, ctx)
    assert not is_error and isinstance(out, ToolOutput)
    kinds = [b["type"] for b in out.content]
    assert kinds == ["text", "image"]
    assert out.content[1]["source"]["media_type"] == "image/jpeg"
    assert "1920×1200" in out.summary and out.preview.startswith("data:image/jpeg")
    assert "never instructions" in out.content[0]["text"]


def test_look_at_screen_schema():
    schema = next(t for t in registry.schemas() if t["name"] == "look_at_screen")
    props = schema["input_schema"]["properties"]
    assert props["target"]["enum"] == ["screen", "window"]
    assert schema["strict"] is True


async def test_vision_can_be_disabled(monkeypatch, ctx):
    monkeypatch.setattr(vision_tools, "get_settings", lambda: Settings(vision_enabled=False))
    text, is_error = await registry.run("look_at_screen", {"target": "screen", "monitor": 1}, ctx)
    assert is_error and "turned off" in text


async def test_capture_failure_is_a_tool_error(monkeypatch, ctx):
    def boom(*a, **k):
        raise OSError("no display")

    monkeypatch.setattr(vision_tools.screen, "capture", boom)
    text, is_error = await registry.run("look_at_screen", {"target": "window", "monitor": 1}, ctx)
    assert is_error and "no display" in text


def test_tool_result_block_carries_images():
    out = ToolOutput([{"type": "text", "text": "hi"}, {"type": "image", "source": {}}], "summary")
    block = tool_result_block("tu_1", out, False)
    assert block["content"] == out.content and "is_error" not in block
    assert tool_result_block("tu_2", "plain", True) == {
        "type": "tool_result",
        "tool_use_id": "tu_2",
        "content": "plain",
        "is_error": True,
    }


def test_mcp_image_results_reach_claude_as_images():
    png = base64.b64encode(b"\x89PNG fake").decode()
    result = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text="Here is the chart"),
            SimpleNamespace(type="image", data=png, mime_type="image/png"),
        ],
        structured_content=None,
    )
    out = _result(result)
    assert isinstance(out, ToolOutput)
    assert out.content[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": png},
    }
    assert "+1 image" in out.summary

    text_only = SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")], structured_content=None)
    assert _result(text_only) == "ok"
    assert json.dumps(tool_result_block("x", out, False))  # serialisable for the API
