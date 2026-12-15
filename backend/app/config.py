"""Typed runtime configuration, loaded from environment variables / .env."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), env_prefix="NOVA_", extra="ignore")

    # --- Assistant identity ---
    assistant_name: str = "Nova"
    user_name: str = "there"

    # --- LLM ---
    llm_model: str = "claude-opus-5-5"
    # Effort controls thinking depth; "low" keeps voice replies snappy.
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    llm_max_tokens: int = 4096
    # Fast mode: up to ~2.5x faster output on Claude Opus 5.5, at premium pricing.
    llm_fast_mode: bool = False
    # Server-side web search tool (Anthropic-hosted).
    llm_web_search: bool = True

    # --- Speech-to-text (faster-whisper) ---
    stt_model: str = "base.en"  # tiny.en | base.en | small.en | distil-large-v3 | large-v3-turbo
    stt_device: Literal["auto", "cpu", "cuda"] = "auto"
    stt_compute_type: str = "int8"  # int8 on CPU, float16 / int8_float16 on GPU
    stt_language: str = "en"

    # --- Text-to-speech ---
    tts_provider: Literal["kokoro", "edge"] = "kokoro"
    kokoro_model_path: str = "models/kokoro-v1.0.int8.onnx"
    kokoro_voices_path: str = "models/voices-v1.0.bin"
    kokoro_voice: str = "af_heart"
    kokoro_speed: float = 1.05
    tts_voice: str = "en-US-AvaMultilingualNeural"  # edge-tts voice
    tts_rate: str = "+8%"

    # --- Memory / RAG ---
    memory_enabled: bool = True
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Auto-recall: memories/doc chunks at least this similar are attached to each message
    recall_min_similarity: float = 0.62
    recall_max_items: int = 4
    max_upload_mb: int = 15

    # --- Wake word ---
    # Extra spellings Whisper produces for the assistant's name
    wake_aliases: list[str] = ["noah", "nava", "nover", "know va", "no va", "innova"]
    # After a reply, keep listening this long without needing the wake word
    followup_seconds: float = 8.0

    # --- Streaming / speculation ---
    stt_partials: bool = True  # live captions while the user is still speaking
    partial_interval_ms: int = 600  # min new audio between partial transcripts
    speculative: bool = True  # on a pause, transcribe + start Claude before the endpoint fires

    # --- Specialists / background agents ---
    routing: bool = True  # pick a specialist per turn with the local semantic router
    background_agents: bool = True  # allow delegate_task
    background_effort: str = "high"  # sub-agents can afford to think; the voice loop can't
    background_max_tokens: int = 16000
    background_timeout_s: float = 300
    background_max_running: int = 3

    # --- Vision ---
    vision_enabled: bool = True  # allow the look_at_screen tool
    # Long edge sent to Claude. Up to 2576 is accepted; cost and latency scale with pixel area
    # (~2.9k image tokens at 1920x1200 vs ~1.3k at 1280x800). Small UI text needs >= 1600 on a 4K/QHD screen.
    vision_max_edge: int = 1920

    # --- Integrations (MCP) ---
    # Claude Desktop-style {"mcpServers": {...}} file; missing file = no integrations
    mcp_config: str = "mcp_servers.json"

    # --- Server ---
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://tauri.localhost",  # desktop app (Windows)
        "tauri://localhost",  # desktop app (macOS / Linux)
    ]
    data_dir: str = "data"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
