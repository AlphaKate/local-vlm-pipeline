"""Export a multi-video static Material 3 Results Viewer snapshot to docs/ for GitHub Pages."""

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
    WORK_DIR,
    WORK_FRAMES_DIR,
)
from src.functional_stage import FUNCTIONAL_PRESETS, load_functional_observations
from src.map_stage import load_existing_observations

DOCS_DIR = BASE_DIR / "docs"
RUNS_DIR = WORK_DIR / "runs"


def _load_run_bundle(
    run_id: str,
    *,
    frames_dir: Path,
    manifest_path: Path,
    story_obs_path: Path,
    func_obs_path: Path,
    output_dir: Path,
    meta_path: Path | None = None,
    max_frames: int | None = None,
) -> tuple[dict[str, Any], list[Path], list[Path]]:
    """Read one run's manifest, observations, metadata, and output files."""
    meta: dict[str, Any] = {}
    if meta_path and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        except Exception:
            meta = {}

    manifest: dict[str, Any] | None = None
    frame_files: list[Path] = []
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
                frame_files.append(src_img)

    story_obs: list[dict[str, Any]] = []
    if story_obs_path.is_file():
        obs_map = load_existing_observations(story_obs_path)
        story_obs = [r.model_dump() for r in sorted(obs_map.values(), key=lambda x: x.frame_ids[0])]

    func_obs: list[dict[str, Any]] = []
    if func_obs_path.is_file():
        fmap = load_functional_observations(func_obs_path)
        func_obs = [r.model_dump() for r in sorted(fmap.values(), key=lambda x: x.frame_id)]

    outputs: list[dict[str, Any]] = []
    output_files: list[Path] = []
    if output_dir.is_dir():
        for js_file in sorted(output_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(js_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            output_files.append(js_file)
            md_file = output_dir / f"{js_file.stem}.md"
            if md_file.is_file():
                output_files.append(md_file)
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

    inferred_interval = (manifest or {}).get("interval_sec", 0.25)
    inferred_fps = meta.get("fps") or (manifest or {}).get("fps") or (round(1.0 / inferred_interval, 2) if inferred_interval else 4.0)
    bundle = {
        "run_id": meta.get("run_id", run_id),
        "title": meta.get("title", run_id),
        "source_url": meta.get("source_url", ""),
        "fps": inferred_fps,
        "interval_sec": meta.get("interval_sec", inferred_interval),
        "manifest": manifest,
        "story_observations": story_obs,
        "functional_observations": func_obs,
        "outputs": outputs,
    }
    return bundle, frame_files, output_files


def list_archived_runs(runs_dir: Path = RUNS_DIR) -> list[dict[str, Any]]:
    """Load all archived runs under work/runs/ ordered newest-first."""
    if not runs_dir.is_dir():
        return []
    run_dirs = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir() and (d / "frames_manifest.json").is_file()],
        key=lambda d: (d / "frames_manifest.json").stat().st_mtime,
        reverse=True,
    )
    bundles: list[dict[str, Any]] = []
    for d in run_dirs:
        bundle, _, _ = _load_run_bundle(
            d.name,
            frames_dir=d / "frames",
            manifest_path=d / "frames_manifest.json",
            story_obs_path=d / "observations.jsonl",
            func_obs_path=d / "functional_observations.jsonl",
            output_dir=d / "output",
            meta_path=d / "run_meta.json",
        )
        bundles.append(bundle)
    return bundles


def export_static_pages(
    *,
    docs_dir: Path = DOCS_DIR,
    frames_dir: Path = WORK_FRAMES_DIR,
    manifest_path: Path = FRAMES_MANIFEST_PATH,
    story_obs_path: Path = OBSERVATIONS_PATH,
    func_obs_path: Path = FUNCTIONAL_OBSERVATIONS_PATH,
    output_dir: Path = OUTPUT_DIR,
    runs_dir: Path = RUNS_DIR,
    web_dir: Path = WEB_DIR,
    max_frames: int | None = None,
) -> Path:
    """Build docs/ containing the Material 3 viewer + all preserved multi-video runs."""
    if docs_dir.exists():
        shutil.rmtree(docs_dir)

    assets_dir = docs_dir / "assets"
    data_dir = docs_dir / "data"
    out_frames_dir = docs_dir / "frames"
    out_reports_dir = data_dir / "outputs"
    out_runs_dir = docs_dir / "runs"

    for d in (assets_dir, out_frames_dir, out_reports_dir, out_runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    html = (web_dir / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/assets/', 'href="./assets/').replace('src="/assets/', 'src="./assets/')
    html = html.replace('./assets/styles.css"', f'./assets/styles.css?v={APP_VERSION}"')
    html = html.replace('./assets/app.js"', f'./assets/app.js?v={APP_VERSION}"')
    flag_script = f'  <script>window.STATIC_SNAPSHOT = true;</script>\n  <script src="./assets/app.js?v={APP_VERSION}"></script>'
    html = html.replace(f'  <script src="./assets/app.js?v={APP_VERSION}"></script>', flag_script)
    (docs_dir / "index.html").write_text(html, encoding="utf-8")

    shutil.copy2(web_dir / "styles.css", assets_dir / "styles.css")
    shutil.copy2(web_dir / "app.js", assets_dir / "app.js")

    runs_exported: list[dict[str, Any]] = []
    if runs_dir.is_dir():
        run_dirs = sorted(
            [d for d in runs_dir.iterdir() if d.is_dir() and (d / "frames_manifest.json").is_file()],
            key=lambda d: (d / "frames_manifest.json").stat().st_mtime,
            reverse=True,
        )
        for d in run_dirs:
            bundle, r_frames, r_outputs = _load_run_bundle(
                d.name,
                frames_dir=d / "frames",
                manifest_path=d / "frames_manifest.json",
                story_obs_path=d / "observations.jsonl",
                func_obs_path=d / "functional_observations.jsonl",
                output_dir=d / "output",
                meta_path=d / "run_meta.json",
                max_frames=max_frames,
            )
            dst_frames = out_runs_dir / bundle["run_id"] / "frames"
            dst_outputs = out_runs_dir / bundle["run_id"] / "outputs"
            dst_frames.mkdir(parents=True, exist_ok=True)
            dst_outputs.mkdir(parents=True, exist_ok=True)
            for f in r_frames:
                shutil.copy2(f, dst_frames / f.name)
            for o in r_outputs:
                shutil.copy2(o, dst_outputs / o.name)
            runs_exported.append(bundle)

    # Also support single-run workspace export (or backward-compatible top-level mirror)
    if runs_exported:
        # Place videos with active object tracking first so Tracking Studio opens with rich live overlays
        runs_exported.sort(
            key=lambda r: (
                sum(len(o.get("tracked_targets", [])) for o in r.get("functional_observations", [])),
                len((r.get("manifest") or {}).get("frames", [])),
            ),
            reverse=True,
        )
        primary = runs_exported[0]
        # Only mirror JSON outputs at top-level (avoid duplicating large frame folders twice in git)
        p_outputs_dir = out_runs_dir / primary["run_id"] / "outputs"
        for o in p_outputs_dir.glob("*"):
            if o.is_file():
                shutil.copy2(o, out_reports_dir / o.name)
        top_manifest = primary["manifest"]
        top_story_obs = primary["story_observations"]
        top_func_obs = primary["functional_observations"]
        top_outputs = primary["outputs"]
    else:
        primary, r_frames, r_outputs = _load_run_bundle(
            "current",
            frames_dir=frames_dir,
            manifest_path=manifest_path,
            story_obs_path=story_obs_path,
            func_obs_path=func_obs_path,
            output_dir=output_dir,
            max_frames=max_frames,
        )
        for f in r_frames:
            shutil.copy2(f, out_frames_dir / f.name)
        for o in r_outputs:
            shutil.copy2(o, out_reports_dir / o.name)
        dst_frames = out_runs_dir / "current" / "frames"
        dst_outputs = out_runs_dir / "current" / "outputs"
        dst_frames.mkdir(parents=True, exist_ok=True)
        dst_outputs.mkdir(parents=True, exist_ok=True)
        for f in r_frames:
            shutil.copy2(f, dst_frames / f.name)
        for o in r_outputs:
            shutil.copy2(o, dst_outputs / o.name)
        runs_exported = [primary]
        top_manifest = primary["manifest"]
        top_story_obs = primary["story_observations"]
        top_func_obs = primary["functional_observations"]
        top_outputs = primary["outputs"]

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
            "interval_sec": (top_manifest or {}).get("interval_sec", 1.0),
            "analysis_type": "functional" if top_func_obs else "story",
        },
        "presets": FUNCTIONAL_PRESETS,
        "inputs": {"videos": [], "images_count": 0},
        "runs": runs_exported,
        "manifest": top_manifest,
        "story_observations": top_story_obs,
        "functional_observations": top_func_obs,
        "outputs": top_outputs,
        "job": {"running": False, "stage": "idle", "progress": 0, "total": 0, "logs": []},
    }
    (data_dir / "state.json").write_text(
        json.dumps(state_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    total_frames = sum(len((r.get("manifest") or {}).get("frames", [])) for r in runs_exported)
    total_reports = sum(len(r.get("outputs", [])) for r in runs_exported)
    print(
        f"[export-pages] Exported static viewer v{APP_VERSION} to {docs_dir} "
        f"({len(runs_exported)} videos, {total_frames} frames, {total_reports} reports)",
        flush=True,
    )
    return docs_dir
