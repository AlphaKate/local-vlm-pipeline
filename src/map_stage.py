"""Stage 2 (Map): Factual, anti-hallucination frame analysis with idempotent resume."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from config import (
    DEFAULT_MAP_MODEL,
    DEFAULT_WINDOW_SIZE,
    FRAMES_MANIFEST_PATH,
    OBSERVATIONS_PATH,
    WORK_FRAMES_DIR,
)
from src.ollama_client import LocalOllamaClient
from src.schemas import FrameInfo, FramesManifest, MapModelResponse, ObservationRecord

MAP_SYSTEM_PROMPT = """\
You are a strict, factual visual observer analyzing sequential image frames.
Rules:
1. Respond in English ONLY.
2. Describe ONLY what is directly visible in the provided image(s).
3. Do NOT invent objects, people, locations, brand names, emotions, or dialogue that are not clearly visible.
4. Put legible text seen in the image into "visible_text" verbatim; leave it empty if no text is clearly legible.
5. Put any blurry, partially hidden, or ambiguous visual detail into "uncertainties" instead of guessing.
6. Return ONLY valid JSON matching the required schema.
"""


def build_item_key(window: list[FrameInfo]) -> str:
    """Deterministic key tying frame IDs + content hashes together for idempotent resume."""
    ids = "-".join(f.frame_id for f in window)
    hashes = "-".join(f.sha256[:8] for f in window)
    prefix = "frame" if len(window) == 1 else "window"
    return f"{prefix}:{ids}:{hashes}"


def load_existing_observations(observations_path: Path) -> dict[str, ObservationRecord]:
    """Load previously completed Map records keyed by item_key (deduplicated)."""
    existing: dict[str, ObservationRecord] = {}
    if not observations_path.is_file():
        return existing

    with observations_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = ObservationRecord.model_validate_json(line)
            except Exception as exc:
                raise ValueError(
                    f"Corrupted JSONL line {line_no} in {observations_path}: {exc}"
                ) from exc
            existing[record.item_key] = record
    return existing


def _append_observation(observations_path: Path, record: ObservationRecord) -> None:
    observations_path.parent.mkdir(parents=True, exist_ok=True)
    with observations_path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())


def _chunk_frames(frames: list[FrameInfo], window_size: int) -> list[list[FrameInfo]]:
    if window_size < 1 or window_size > 4:
        raise ValueError("window_size must be between 1 and 4 to avoid overloading local VLM memory.")
    return [frames[i : i + window_size] for i in range(0, len(frames), window_size)]


def _build_map_user_prompt(window: list[FrameInfo]) -> str:
    if len(window) == 1:
        f = window[0]
        ts = f" (timestamp {f.timestamp_sec:.2f}s)" if f.timestamp_sec is not None else ""
        return (
            f"Analyze frame {f.frame_id}{ts}. "
            "Report only strictly observable facts: setting, subjects, objects, actions, "
            "legible visible_text, a short 1-3 sentence factual_summary, and uncertainties."
        )
    labels = ", ".join(
        f"{f.frame_id}" + (f"@{f.timestamp_sec:.2f}s" if f.timestamp_sec is not None else "")
        for f in window
    )
    return (
        f"Analyze these {len(window)} sequential frames in chronological order ({labels}). "
        "Describe only directly observable facts and visible progression across the frames without inventing unseen events."
    )


def run_map_stage(
    *,
    client: LocalOllamaClient,
    model: str = DEFAULT_MAP_MODEL,
    frames_dir: Path = WORK_FRAMES_DIR,
    manifest_path: Path = FRAMES_MANIFEST_PATH,
    observations_path: Path = OBSERVATIONS_PATH,
    window_size: int = DEFAULT_WINDOW_SIZE,
    reset: bool = False,
) -> list[ObservationRecord]:
    """Run factual Map over prepared frames, resuming cleanly without duplicate entries."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frames manifest not found at {manifest_path}. Run the 'prepare' stage first."
        )

    manifest = FramesManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if not manifest.frames:
        raise ValueError("Frames manifest contains 0 frames.")

    if reset and observations_path.exists():
        observations_path.unlink()

    client.ensure_model_available(model)

    existing = load_existing_observations(observations_path)
    windows = _chunk_frames(manifest.frames, window_size)
    ordered_records: list[ObservationRecord] = []

    total = len(windows)
    skipped = 0
    processed = 0

    for idx, window in enumerate(windows, start=1):
        key = build_item_key(window)
        if key in existing:
            skipped += 1
            ordered_records.append(existing[key])
            print(f"[map] ({idx}/{total}) Skipping already processed {key}", flush=True)
            continue

        image_paths = [frames_dir / f.file for f in window]
        for img_path in image_paths:
            if not img_path.is_file():
                raise FileNotFoundError(f"Frame file missing: {img_path}")

        print(f"[map] ({idx}/{total}) Analyzing {[f.frame_id for f in window]} with {model}...", flush=True)
        parsed, elapsed = client.chat_structured(
            model=model,
            system_prompt=MAP_SYSTEM_PROMPT,
            user_prompt=_build_map_user_prompt(window),
            response_model=MapModelResponse,
            image_paths=image_paths,
            temperature=0.1,
            num_predict=2048,
        )

        record = ObservationRecord(
            item_key=key,
            frame_ids=[f.frame_id for f in window],
            files=[f.file for f in window],
            timestamps_sec=[f.timestamp_sec for f in window],
            model=model,
            elapsed_sec=elapsed,
            created_at=datetime.now(timezone.utc).isoformat(),
            **parsed.model_dump(),
        )
        _append_observation(observations_path, record)
        existing[key] = record
        ordered_records.append(record)
        processed += 1
        print(f"[map] ({idx}/{total}) Done in {elapsed:.1f}s -> {record.factual_summary[:90]}", flush=True)

    print(
        f"[map] Complete: {processed} newly analyzed, {skipped} resumed/skipped, "
        f"{len(ordered_records)} total observations in {observations_path}",
        flush=True,
    )
    return ordered_records
