"""Stage 1: Frame preparation from a local image directory or local video file."""

from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from config import (
    DEFAULT_FPS,
    DEFAULT_INTERVAL_SEC,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_SIDE,
    FRAMES_MANIFEST_PATH,
    IMAGE_EXTENSIONS,
    WORK_FRAMES_DIR,
    find_ffmpeg,
)
from src.schemas import FrameInfo, FramesManifest

_NATURAL_RE = re.compile(r"(\d+)")


def natural_sort_key(path: Path) -> list[int | str]:
    """Natural chronological sort key (e.g. frame2.jpg before frame10.jpg)."""
    parts = _NATURAL_RE.split(path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _clear_directory(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for child in directory.iterdir():
        if child.is_file():
            child.unlink()


def _resize_and_save_jpeg(
    src_path: Path,
    dst_path: Path,
    *,
    max_side: int = DEFAULT_MAX_SIDE,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> tuple[int, int]:
    """Load an image, apply EXIF orientation, downscale if > max_side, save as RGB JPEG."""
    with Image.open(src_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        width, height = img.size
        longest = max(width, height)
        if longest > max_side:
            scale = max_side / float(longest)
            new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
            width, height = img.size
        img.save(dst_path, format="JPEG", quality=quality, optimize=True)
    return width, height


def prepare_from_images(
    images_dir: Path,
    *,
    frames_dir: Path = WORK_FRAMES_DIR,
    manifest_path: Path = FRAMES_MANIFEST_PATH,
    max_side: int = DEFAULT_MAX_SIDE,
    max_frames: int | None = None,
) -> FramesManifest:
    """Sort, renumber (0001.jpg, 0002.jpg, ...), and resize images for local VLM analysis."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    image_paths = sorted(
        [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=natural_sort_key,
    )
    if not image_paths:
        raise ValueError(f"No supported image files found in {images_dir}")

    if max_frames is not None and max_frames > 0:
        image_paths = image_paths[:max_frames]

    _clear_directory(frames_dir)
    frames: list[FrameInfo] = []

    for idx, src_path in enumerate(image_paths, start=1):
        frame_id = f"{idx:04d}"
        out_name = f"{frame_id}.jpg"
        out_path = frames_dir / out_name
        width, height = _resize_and_save_jpeg(src_path, out_path, max_side=max_side)
        frames.append(
            FrameInfo(
                frame_id=frame_id,
                file=out_name,
                source_path=str(src_path.resolve()),
                timestamp_sec=None,
                width=width,
                height=height,
                sha256=_sha256_file(out_path),
            )
        )

    manifest = FramesManifest(
        source_type="images",
        source=str(images_dir.resolve()),
        interval_sec=None,
        max_side=max_side,
        frame_count=len(frames),
        frames=frames,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def prepare_from_video(
    video_path: Path,
    *,
    frames_dir: Path = WORK_FRAMES_DIR,
    manifest_path: Path = FRAMES_MANIFEST_PATH,
    fps: float | None = None,
    interval_sec: float | None = None,
    scene_threshold: float | None = None,
    max_side: int = DEFAULT_MAX_SIDE,
    max_frames: int | None = None,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> FramesManifest:
    """Extract chronological frames from a local video at configurable FPS (or interval_sec)."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg was not found on PATH or in WinGet packages. "
            "Install ffmpeg to extract frames from videos."
        )

    if fps is not None:
        if fps <= 0:
            raise ValueError("fps must be > 0")
        effective_fps = float(fps)
        effective_interval = round(1.0 / effective_fps, 4)
    elif interval_sec is not None:
        if interval_sec <= 0:
            raise ValueError("interval_sec must be > 0")
        effective_interval = float(interval_sec)
        effective_fps = round(1.0 / effective_interval, 4)
    else:
        effective_fps = float(DEFAULT_FPS)
        effective_interval = round(1.0 / effective_fps, 4)

    _clear_directory(frames_dir)
    frames: list[FrameInfo] = []

    with tempfile.TemporaryDirectory(prefix="vlm_frames_") as tmp_str:
        tmp_dir = Path(tmp_str)
        out_pattern = str(tmp_dir / "raw_%06d.jpg")

        scale_filter = (
            f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'"
        )
        if scene_threshold is not None:
            vf = f"select='eq(n,0)+gt(scene,{scene_threshold})',{scale_filter}"
            extra_args = ["-vsync", "vfr"]
        else:
            vf = f"fps={effective_fps},{scale_filter}"
            extra_args = []

        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
        if start_sec is not None and start_sec > 0:
            cmd.extend(["-ss", str(start_sec)])
        cmd.extend(["-i", str(video_path)])
        if duration_sec is not None and duration_sec > 0:
            cmd.extend(["-t", str(duration_sec)])
        cmd.extend(["-vf", vf, *extra_args, "-q:v", "3"])
        if max_frames is not None and max_frames > 0:
            cmd.extend(["-frames:v", str(max_frames)])
        cmd.append(out_pattern)

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed (code {result.returncode}): {result.stderr.strip()}")

        extracted = sorted(tmp_dir.glob("raw_*.jpg"), key=natural_sort_key)
        if not extracted:
            raise RuntimeError(
                f"ffmpeg extracted 0 frames from {video_path}. "
                "Try lowering --scene-threshold or adjusting --fps / --interval / --start."
            )

        base_offset = float(start_sec or 0.0)
        for idx, raw_path in enumerate(extracted, start=1):
            frame_id = f"{idx:04d}"
            out_name = f"{frame_id}.jpg"
            out_path = frames_dir / out_name
            width, height = _resize_and_save_jpeg(raw_path, out_path, max_side=max_side)
            ts = (
                round(base_offset + (idx - 1) / effective_fps, 3)
                if scene_threshold is None
                else None
            )
            frames.append(
                FrameInfo(
                    frame_id=frame_id,
                    file=out_name,
                    source_path=str(video_path.resolve()),
                    timestamp_sec=ts,
                    width=width,
                    height=height,
                    sha256=_sha256_file(out_path),
                )
            )

    manifest = FramesManifest(
        source_type="video",
        source=str(video_path.resolve()),
        fps=None if scene_threshold is not None else effective_fps,
        interval_sec=None if scene_threshold is not None else effective_interval,
        max_side=max_side,
        frame_count=len(frames),
        frames=frames,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest
