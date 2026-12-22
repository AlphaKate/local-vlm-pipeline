"""Configuration and tool discovery for the Local VLM Pipeline."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
INPUT_IMAGES_DIR = INPUT_DIR / "images"
INPUT_VIDEOS_DIR = INPUT_DIR / "videos"
WORK_DIR = BASE_DIR / "work"
WORK_FRAMES_DIR = WORK_DIR / "frames"
FRAMES_MANIFEST_PATH = WORK_DIR / "frames_manifest.json"
OBSERVATIONS_PATH = WORK_DIR / "observations.jsonl"
FUNCTIONAL_OBSERVATIONS_PATH = WORK_DIR / "functional_observations.jsonl"
OUTPUT_DIR = BASE_DIR / "output"
WEB_DIR = BASE_DIR / "web"
RUNTIME_CONFIG_PATH = BASE_DIR / "config.json"
VERSION_PATH = BASE_DIR / "VERSION"


def get_app_version() -> str:
    """Read semantic version from VERSION file (single source of truth)."""
    if VERSION_PATH.is_file():
        val = VERSION_PATH.read_text(encoding="utf-8").strip()
        if val:
            return val
    return "0.0.0"


APP_VERSION = get_app_version()

# Local-only Ollama endpoint (never uploads frames to cloud)
OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA_BASE_URL.startswith(("http://", "https://")):
    OLLAMA_BASE_URL = f"http://{OLLAMA_BASE_URL}"

# Hardware-tuned defaults for CPU-only (i7-10710U, 32GB RAM)
# qwen2.5vl:3b is non-thinking and significantly faster on CPU than thinking models
DEFAULT_MAP_MODEL = "qwen2.5vl:3b"
DEFAULT_REDUCE_MODEL = "qwen2.5vl:3b"
DEFAULT_MAX_SIDE = 640
DEFAULT_JPEG_QUALITY = 82
DEFAULT_FPS = 4.0  # Configurable frames per second (4 fps = 1 frame every 0.25s)
DEFAULT_INTERVAL_SEC = round(1.0 / DEFAULT_FPS, 4)
DEFAULT_WINDOW_SIZE = 1
DEFAULT_TIMEOUT_SEC = 600
DEFAULT_GUI_HOST = "127.0.0.1"
DEFAULT_GUI_PORT = 8765

DEFAULT_RUNTIME_CONFIG: dict[str, Any] = {
    "fps": DEFAULT_FPS,
    "interval_sec": DEFAULT_INTERVAL_SEC,
    "max_side": DEFAULT_MAX_SIDE,
    "max_frames": 60,
    "map_model": DEFAULT_MAP_MODEL,
    "reduce_model": DEFAULT_REDUCE_MODEL,
    "analysis_type": "story",
    "story_mode": "story",
    "functional_preset": "urban_traffic",
    "custom_prompt": "",
    "track_criteria": "vehicle turning right",
}


def load_runtime_config() -> dict[str, Any]:
    """Load persistent user configuration from config.json merged over defaults."""
    cfg = dict(DEFAULT_RUNTIME_CONFIG)
    if RUNTIME_CONFIG_PATH.is_file():
        try:
            loaded = json.loads(RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception:
            pass
    return cfg


def save_runtime_config(updates: dict[str, Any]) -> dict[str, Any]:
    """Persist updated configuration values into config.json."""
    cfg = load_runtime_config()
    for key, val in updates.items():
        if key in DEFAULT_RUNTIME_CONFIG:
            cfg[key] = val
    RUNTIME_CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg

ALLOWED_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}


def find_ffmpeg() -> str | None:
    """Locate ffmpeg on PATH or in common Windows/WinGet install locations (resolved path)."""
    found = shutil.which("ffmpeg")
    if found:
        resolved = Path(found).resolve()
        if resolved.is_file():
            return str(resolved)

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        winget_pkgs = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.is_dir():
            for match in winget_pkgs.rglob("ffmpeg.exe"):
                if match.is_file():
                    return str(match.resolve())

        link = Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
        if link.is_file():
            return str(link.resolve())

    return None


def ensure_directories() -> None:
    """Ensure all standard pipeline directories exist."""
    for path in (
        INPUT_IMAGES_DIR,
        INPUT_VIDEOS_DIR,
        WORK_FRAMES_DIR,
        OUTPUT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
