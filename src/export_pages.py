"""Export a self-contained static Material 3 Results Viewer snapshot to docs/ for GitHub Pages."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import (
    APP_VERSION,
    BASE_DIR,
    FRAMES_MANIFEST_PATH,
    FUNCTIONAL_OBSERVATIONS_PATH,
    OBSERVATIONS_PATH,
    OUTPUT_DIR,
    WEB_DIR,
    WORK_FRAMES_DIR,
)
from src.functional_stage import FUNCTIONAL_PRESETS, load_functional_observations
from src.map_stage import load_existing_observations

DOCS_DIR = BASE_DIR / "docs"


def export_static_pages(
    *,
    docs_dir: Path = DOCS_DIR,
    frames_dir: Path = WORK_FRAMES_DIR,
    manifest_path: Path = FRAMES_MANIFEST_PATH,
    story_obs_path: Path = OBSERVATIONS_PATH,
    func_obs_path: Path = FUNCTIONAL_OBSERVATIONS_PATH,
    output_dir: Path = OUTPUT_DIR,
    web_dir: Path = WEB_DIR,
    max_frames: int | None = None,
) -> Path:
    """Build docs/ containing the Material 3 viewer + current frames, observations, and JSON reports."""
    if docs_dir.exists():
        shutil.rmtree(docs_dir)

    assets_dir = docs_dir / "assets"
    out_frames_dir = docs_dir / "frames"
    data_dir = docs_dir / "data"
    out_reports_dir = data_dir / "outputs"

    for d in (assets_dir, out_frames_dir, out_reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Prevent Jekyll processing on GitHub Pages
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    # Copy web assets and inject STATIC_SNAPSHOT flag into index.html
    html = (web_dir / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/assets/', 'href="./assets/').replace('src="/assets/', 'src="./assets/')
    flag_script = "  <script>window.STATIC_SNAPSHOT = true;</script>\n  <script src=\"./assets/app.js\"></script>"
    html = html.replace('  <script src="./assets/app.js"></script>', flag_script)
    (docs_dir / "index.html").write_text(html, encoding="utf-8")

    shutil.copy2(web_dir / "styles.css", assets_dir / "styles.css")
    shutil.copy2(web_dir / "app.js", assets_dir / "app.js")

    # Load and optionally slice manifest + copy frame JPEGs
    manifest: dict[str, Any] | None = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        frames = manifest.get("frames", [])
        if max_frames is not None and max_frames > 0:
            frames = frames[:max_frames]
            manifest["frames"] = frames
            manifest["frame_count"] = len(frames)
        for frame in frames:
            src_img = frames_dir / frame["file"]
            if src_img.is_file():
                shutil.copy2(src_img, out_frames_dir / frame["file"])

    # Load observations
    story_obs: list[dict[str, Any]] = []
    if story_obs_path.is_file():
        obs_map = load_existing_observations(story_obs_path)
        story_obs = [r.model_dump() for r in sorted(obs_map.values(), key=lambda x: x.frame_ids[0])]

    func_obs: list[dict[str, Any]] = []
    if func_obs_path.is_file():
        fmap = load_functional_observations(func_obs_path)
        func_obs = [r.model_dump() for r in sorted(fmap.values(), key=lambda x: x.frame_id)]

    # Copy JSON & MD reports and build index list
    outputs: list[dict[str, Any]] = []
    if output_dir.is_dir():
        for js_file in sorted(output_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(js_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            shutil.copy2(js_file, out_reports_dir / js_file.name)
            md_file = output_dir / f"{js_file.stem}.md"
            if md_file.is_file():
                shutil.copy2(md_file, out_reports_dir / md_file.name)
            outputs.append(
                {
                    "name": js_file.stem,
                    "json_file": js_file.name,
                    "md_file": md_file.name if md_file.is_file() else None,
                    "analysis_type": data.get("analysis_type", "story"),
                    "mode": data.get("mode", data.get("preset", "story")),
                    "title": data.get("title", js_file.stem),
                    "created_at": data.get("created_at", ""),
                }
            )

    state_payload = {
        "static_snapshot": True,
        "snapshot_created_at": datetime.now(timezone.utc).isoformat(),
        "version": APP_VERSION,
        "health": {
            "ollama_ok": True,
            "ollama_url": "static-snapshot",
            "models": ["qwen2.5vl:3b"],
            "ffmpeg": True,
        },
        "config": {
            "interval_sec": (manifest or {}).get("interval_sec", 1.0),
            "analysis_type": "functional" if func_obs else "story",
        },
        "presets": FUNCTIONAL_PRESETS,
        "inputs": {"videos": [], "images_count": 0},
        "manifest": manifest,
        "story_observations": story_obs,
        "functional_observations": func_obs,
        "outputs": outputs,
        "job": {"running": False, "stage": "idle", "progress": 0, "total": 0, "logs": []},
    }
    (data_dir / "state.json").write_text(
        json.dumps(state_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[export-pages] Exported static viewer v{APP_VERSION} to {docs_dir} "
        f"({len((manifest or {}).get('frames', []))} frames, {len(outputs)} reports)",
        flush=True,
    )
    return docs_dir
