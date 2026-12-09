"""Built-in local tools: system control, apps, timers, notes."""

import asyncio
import json
import os
import platform
import re
import subprocess
import time
import webbrowser
from datetime import datetime
from typing import Literal

import psutil
from pydantic import BaseModel, Field

from app.agent.tools.registry import ToolContext, ToolRegistry

registry = ToolRegistry()
IS_WINDOWS = platform.system() == "Windows"


class NoArgs(BaseModel):
    pass


# ---------------------------------------------------------------- time & system
@registry.tool("get_datetime", "Get the current local date, time and weekday.", NoArgs)
async def get_datetime(_: NoArgs, ctx: ToolContext) -> str:
    return datetime.now().astimezone().strftime("%A, %d %B %Y, %I:%M %p %Z")


@registry.tool(
    "system_status", "Get CPU, memory, disk and battery usage of this computer, plus uptime.", NoArgs
)
async def system_status(_: NoArgs, ctx: ToolContext) -> dict:
    battery = psutil.sensors_battery()
    disk_root = os.environ.get("SystemDrive", "C:") + "\\" if IS_WINDOWS else "/"
    return {
        "cpu_percent": psutil.cpu_percent(interval=0.2),
        "memory_percent": psutil.virtual_memory().percent,
        "disk_percent": psutil.disk_usage(disk_root).percent,
        "battery_percent": round(battery.percent) if battery else None,
        "plugged_in": battery.power_plugged if battery else None,
        "uptime_hours": round((time.time() - psutil.boot_time()) / 3600, 1),
    }


# ---------------------------------------------------------------- web & apps
class OpenWebsiteArgs(BaseModel):
    url: str = Field(description="Full URL or bare domain, e.g. 'youtube.com' or 'https://github.com'.")


@registry.tool("open_website", "Open a website in the user's default browser.", OpenWebsiteArgs)
async def open_website(args: OpenWebsiteArgs, ctx: ToolContext) -> str:
    url = args.url.strip()
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    if not re.match(r"^https?://[\w.-]+(:\d+)?(/\S*)?$", url, re.I):
        raise ValueError(f"Refusing to open malformed URL: {url!r}")
    await asyncio.to_thread(webbrowser.open, url, 2)
    return f"Opened {url}"


# Friendly names -> launch targets (Windows). Anything else goes through `start`.
_WINDOWS_APPS = {
    "notepad": "notepad",
    "calculator": "calc",
    "paint": "mspaint",
    "file explorer": "explorer",
    "explorer": "explorer",
    "settings": "ms-settings:",
    "task manager": "taskmgr",
    "command prompt": "cmd",
    "terminal": "wt",
    "powershell": "powershell",
    "vs code": "code",
    "visual studio code": "code",
    "chrome": "chrome",
    "google chrome": "chrome",
    "edge": "msedge",
    "microsoft edge": "msedge",
    "spotify": "spotify:",
    "camera": "microsoft.windows.camera:",
    "word": "winword",
    "excel": "excel",
    "powerpoint": "powerpnt",
}
_SAFE_NAME = re.compile(r"^[\w .+\-]{1,60}$")


class OpenAppArgs(BaseModel):
    name: str = Field(description="Application name, e.g. 'notepad', 'chrome', 'vs code', 'spotify'.")


@registry.tool("open_application", "Launch a desktop application on this computer.", OpenAppArgs)
async def open_application(args: OpenAppArgs, ctx: ToolContext) -> str:
    name = args.name.strip().lower()
    if not _SAFE_NAME.match(name):
        raise ValueError("Application name contains unsupported characters")
    system = platform.system()
    if system == "Windows":
        target = _WINDOWS_APPS.get(name, name)
        # `start` resolves App Paths registrations and URI schemes (ms-settings:, spotify:).
        cmd, kw = ["cmd", "/c", "start", "", target], {"creationflags": subprocess.CREATE_NO_WINDOW}
    elif system == "Darwin":
        cmd, kw = ["open", "-a", args.name.strip()], {}
    else:
        cmd, kw = [name.replace(" ", "-")], {"start_new_session": True}
    await asyncio.to_thread(subprocess.Popen, cmd, **kw)
    return f"Launching {args.name}"


class MediaArgs(BaseModel):
    action: Literal["play_pause", "next", "previous", "volume_up", "volume_down", "mute"]
    steps: int = Field(default=5, ge=1, le=25, description="Repeat count for volume up/down (each ~2%).")


_VK = {
    "play_pause": 0xB3,
    "next": 0xB0,
    "previous": 0xB1,
    "volume_up": 0xAF,
    "volume_down": 0xAE,
    "mute": 0xAD,
}


@registry.tool("media_control", "Control media playback and system volume (Windows media keys).", MediaArgs)
async def media_control(args: MediaArgs, ctx: ToolContext) -> str:
    if not IS_WINDOWS:
        return "Media control is only implemented on Windows."
    import ctypes

    vk = _VK[args.action]
    repeat = args.steps if args.action.startswith("volume_") else 1
    for _ in range(repeat):
        ctypes.windll.user32.keybd_event(vk, 0, 0, 0)  # key down
        ctypes.windll.user32.keybd_event(vk, 0, 2, 0)  # key up
    return f"Done: {args.action.replace('_', ' ')}"


# ---------------------------------------------------------------- timers
class TimerArgs(BaseModel):
    seconds: int = Field(ge=1, le=86_400, description="Duration in seconds.")
    label: str = Field(description="What the timer is for, e.g. 'tea' or 'stand-up meeting'.")


@registry.tool(
    "set_timer", "Start a countdown timer; the assistant will announce it out loud when done.", TimerArgs
)
async def set_timer(args: TimerArgs, ctx: ToolContext) -> str:
    async def fire() -> None:
        await asyncio.sleep(args.seconds)
        await ctx.notify({"type": "timer_done", "label": args.label})

    task = asyncio.create_task(fire())
    ctx.background.add(task)
    task.add_done_callback(ctx.background.discard)
    due = datetime.now().timestamp() + args.seconds
    return f"Timer '{args.label}' set, due at {datetime.fromtimestamp(due).strftime('%I:%M:%S %p')}"


# ---------------------------------------------------------------- notes (long-term memory, v1)
class NoteArgs(BaseModel):
    text: str = Field(description="The note or fact to remember.")


def _notes_path(ctx: ToolContext):
    ctx.data_dir.mkdir(parents=True, exist_ok=True)
    return ctx.data_dir / "notes.json"


@registry.tool("save_note", "Remember a note or fact about the user for later conversations.", NoteArgs)
async def save_note(args: NoteArgs, ctx: ToolContext) -> str:
    path = _notes_path(ctx)
    notes = json.loads(path.read_text("utf-8")) if path.exists() else []
    notes.append({"text": args.text, "created": datetime.now().isoformat(timespec="seconds")})
    path.write_text(json.dumps(notes, indent=2), "utf-8")
    return f"Saved. {len(notes)} notes stored."


@registry.tool("list_notes", "Recall all notes and facts saved earlier.", NoArgs)
async def list_notes(_: NoArgs, ctx: ToolContext) -> list | str:
    path = _notes_path(ctx)
    notes = json.loads(path.read_text("utf-8")) if path.exists() else []
    return notes or "No notes saved yet."
