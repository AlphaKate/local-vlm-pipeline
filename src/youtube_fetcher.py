"""Optional YouTube downloader (saves locally to input/videos/ for offline analysis)."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from config import INPUT_VIDEOS_DIR, find_ffmpeg


def _parse_time_to_seconds(value: str) -> float:
    """Parse HH:MM:SS, MM:SS, or raw seconds string into float seconds."""
    text = value.strip()
    if ":" not in text:
        return float(text)
    parts = [float(p) for p in text.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"Unsupported timestamp format: '{value}' (use SS, MM:SS, or HH:MM:SS)")


def _sanitize_slug(title: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", title).strip("_")
    return (slug[:max_len] or "video").lower()


def download_youtube_video(
    url: str,
    *,
    output_dir: Path = INPUT_VIDEOS_DIR,
    max_height: int = 720,
    start_time: str | None = None,
    end_time: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Download a public YouTube video (or clip) locally into input/videos/.

    Only this optional download step uses the internet. Once saved locally,
    all frame extraction, Map, and Reduce stages run 100% locally and offline.
    """
    ffmpeg_path = find_ffmpeg()
    ffmpeg_dir: str | None = None
    if ffmpeg_path:
        ffmpeg_dir = str(Path(ffmpeg_path).resolve().parent)
        # Ensure ffmpeg is on PATH BEFORE importing/initializing yt_dlp (FFmpegFD caches availability)
        current_path = os.environ.get("PATH", "")
        if ffmpeg_dir.lower() not in current_path.lower():
            os.environ["PATH"] = f"{ffmpeg_dir}{os.pathsep}{current_path}"

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is not installed in the active environment. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)

    # Probe metadata first to build a clean deterministic local filename
    probe_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(probe_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    video_id = info.get("id", "yt")
    title_slug = _sanitize_slug(info.get("title", "video"))
    clip_suffix = ""
    start_sec = _parse_time_to_seconds(start_time) if start_time else None
    end_sec = _parse_time_to_seconds(end_time) if end_time else None
    if start_sec is not None or end_sec is not None:
        s_tag = int(start_sec or 0)
        e_tag = int(end_sec) if end_sec is not None else "end"
        clip_suffix = f"_{s_tag}s-{e_tag}s"

    target_path = output_dir / f"{video_id}_{title_slug}{clip_suffix}.mp4"
    if target_path.exists() and not overwrite:
        print(f"[youtube] Already downloaded locally: {target_path}")
        return target_path

    # Prefer H.264/mp4 <= max_height for maximum compatibility with ffmpeg & low bandwidth
    fmt = (
        f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"best[height<={max_height}][ext=mp4]/"
        f"best[height<={max_height}]/best"
    )

    ydl_opts: dict = {
        "format": fmt,
        "outtmpl": str(target_path.with_suffix(".%(ext)s")),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "overwrites": overwrite,
        "quiet": False,
    }
    if ffmpeg_dir:
        ydl_opts["ffmpeg_location"] = ffmpeg_dir
    node_path = shutil.which("node")
    if node_path:
        ydl_opts["js_runtimes"] = {"node": {"path": node_path}}

    if start_sec is not None or end_sec is not None:
        if not ffmpeg_path:
            raise RuntimeError("ffmpeg is required when using --start or --end clip downloads.")
        from yt_dlp.utils import download_range_func

        duration = info.get("duration")
        s_val = start_sec if start_sec is not None else 0.0
        if end_sec is not None:
            e_val = min(end_sec, float(duration)) if duration else end_sec
        else:
            e_val = float(duration) if duration else float("inf")
        if e_val <= s_val:
            raise ValueError(f"end_time ({end_time}) must be greater than start_time ({start_time}).")
        ydl_opts["download_ranges"] = download_range_func(None, [(s_val, e_val)])
        ydl_opts["force_keyframes_at_cuts"] = True

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    if target_path.exists():
        return target_path

    # Fallback if yt-dlp saved under a different container extension
    matches = sorted(output_dir.glob(f"{video_id}_{title_slug}{clip_suffix}.*"))
    if matches:
        return matches[0]
    raise RuntimeError(f"Download completed but expected output file not found in {output_dir}")
