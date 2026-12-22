"""CLI entrypoint for the Local VLM Pipeline (Storytelling, Functional Analytics & Material 3 GUI)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import (
    APP_VERSION,
    DEFAULT_FPS,
    DEFAULT_GUI_HOST,
    DEFAULT_GUI_PORT,
    DEFAULT_INTERVAL_SEC,
    DEFAULT_MAP_MODEL,
    DEFAULT_MAX_SIDE,
    DEFAULT_REDUCE_MODEL,
    DEFAULT_WINDOW_SIZE,
    FRAMES_MANIFEST_PATH,
    FUNCTIONAL_OBSERVATIONS_PATH,
    INPUT_VIDEOS_DIR,
    OBSERVATIONS_PATH,
    OLLAMA_BASE_URL,
    OUTPUT_DIR,
    WORK_FRAMES_DIR,
    ensure_directories,
    find_ffmpeg,
    load_runtime_config,
)
from gui_server import serve_gui
from src.cv_tracker import run_cv_tracking_stage
from src.export_pages import export_static_pages
from src.functional_stage import (
    FUNCTIONAL_PRESETS,
    run_functional_map_stage,
    run_functional_reduce_stage,
)
from src.map_stage import run_map_stage
from src.ollama_client import LocalOllamaClient
from src.prepare_frames import prepare_from_images, prepare_from_video
from src.reduce_stage import run_reduce_stage
from src.youtube_fetcher import download_youtube_video


def _cmd_check(args: argparse.Namespace) -> int:
    ensure_directories()
    client = LocalOllamaClient(base_url=args.ollama_url)
    models = client.list_models()
    ffmpeg = find_ffmpeg()
    cfg = load_runtime_config()
    try:
        import yt_dlp  # noqa: F401
        ytdlp_status = "installed"
    except ImportError:
        ytdlp_status = "NOT installed"

    print(f"App version     : v{APP_VERSION}")
    print(f"Ollama endpoint : {client.base_url} (OK, strictly local)")
    print(f"Installed models: {models}")
    print(f"FFmpeg          : {ffmpeg or 'NOT FOUND'}")
    print(f"yt-dlp          : {ytdlp_status}")
    print(f"Default sampling: {cfg.get('fps', DEFAULT_FPS)} fps (interval={cfg['interval_sec']}s)")
    print(f"Default analysis: {cfg['analysis_type']}")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    serve_gui(host=args.host, port=args.port, ollama_url=args.ollama_url, pin=args.pin)
    return 0


def _cmd_export_pages(args: argparse.Namespace) -> int:
    export_static_pages(max_frames=args.max_frames)
    return 0


def _cmd_track(args: argparse.Namespace) -> int:
    ensure_directories()
    run_cv_tracking_stage(
        frames_dir=WORK_FRAMES_DIR,
        manifest_path=FRAMES_MANIFEST_PATH,
        observations_path=FUNCTIONAL_OBSERVATIONS_PATH,
        output_dir=OUTPUT_DIR,
        output_name=args.out_name,
        video_path=Path(args.video) if args.video else None,
        track_criteria=args.track_criteria,
        imgsz=args.imgsz,
        conf=args.conf,
    )
    return 0


def _cmd_fetch_youtube(args: argparse.Namespace) -> int:
    ensure_directories()
    path = download_youtube_video(
        args.url,
        output_dir=Path(args.output_dir),
        max_height=args.max_height,
        start_time=args.start,
        end_time=args.end,
        overwrite=args.overwrite,
    )
    print(f"[fetch-youtube] Ready for offline analysis: {path}")
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    ensure_directories()
    if args.video:
        manifest = prepare_from_video(
            Path(args.video),
            frames_dir=WORK_FRAMES_DIR,
            manifest_path=FRAMES_MANIFEST_PATH,
            fps=args.fps,
            interval_sec=args.interval,
            scene_threshold=args.scene_threshold,
            max_side=args.max_side,
            max_frames=args.max_frames,
            start_sec=args.start_sec,
            duration_sec=args.duration_sec,
        )
    elif args.images:
        manifest = prepare_from_images(
            Path(args.images),
            frames_dir=WORK_FRAMES_DIR,
            manifest_path=FRAMES_MANIFEST_PATH,
            max_side=args.max_side,
            max_frames=args.max_frames,
        )
    else:
        raise ValueError("Provide either --video <path> or --images <dir>.")

    print(
        f"[prepare] Prepared {manifest.frame_count} frames in {WORK_FRAMES_DIR} "
        f"(fps={manifest.fps}, interval={manifest.interval_sec}s, manifest: {FRAMES_MANIFEST_PATH})"
    )
    return 0


def _cmd_map(args: argparse.Namespace) -> int:
    ensure_directories()
    client = LocalOllamaClient(base_url=args.ollama_url, think=args.think)
    run_map_stage(
        client=client,
        model=args.model,
        frames_dir=WORK_FRAMES_DIR,
        manifest_path=FRAMES_MANIFEST_PATH,
        observations_path=OBSERVATIONS_PATH,
        window_size=args.window_size,
        reset=args.reset,
    )
    return 0


def _cmd_reduce(args: argparse.Namespace) -> int:
    ensure_directories()
    client = LocalOllamaClient(base_url=args.ollama_url, think=args.think)
    run_reduce_stage(
        client=client,
        model=args.model,
        observations_path=OBSERVATIONS_PATH,
        output_dir=OUTPUT_DIR,
        mode=args.mode,
        output_name=args.out_name,
        temperature=args.temperature,
    )
    return 0


def _cmd_functional_map(args: argparse.Namespace) -> int:
    ensure_directories()
    client = LocalOllamaClient(base_url=args.ollama_url, think=args.think)
    run_functional_map_stage(
        client=client,
        model=args.model,
        frames_dir=WORK_FRAMES_DIR,
        manifest_path=FRAMES_MANIFEST_PATH,
        observations_path=FUNCTIONAL_OBSERVATIONS_PATH,
        preset=args.preset,
        custom_prompt=args.custom_prompt,
        track_criteria=args.track_criteria,
        reset=args.reset,
    )
    return 0


def _cmd_functional_reduce(args: argparse.Namespace) -> int:
    ensure_directories()
    client = LocalOllamaClient(base_url=args.ollama_url, think=args.think)
    run_functional_reduce_stage(
        client=client,
        model=args.model,
        observations_path=FUNCTIONAL_OBSERVATIONS_PATH,
        output_dir=OUTPUT_DIR,
        output_name=args.out_name,
        temperature=args.temperature,
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    ensure_directories()
    video_path: Path | None = Path(args.video) if args.video else None

    if args.youtube:
        video_path = download_youtube_video(
            args.youtube,
            output_dir=INPUT_VIDEOS_DIR,
            max_height=args.max_height,
            start_time=args.yt_start,
            end_time=args.yt_end,
            overwrite=False,
        )

    if video_path is not None:
        prepare_from_video(
            video_path,
            frames_dir=WORK_FRAMES_DIR,
            manifest_path=FRAMES_MANIFEST_PATH,
            fps=args.fps,
            interval_sec=args.interval,
            scene_threshold=args.scene_threshold,
            max_side=args.max_side,
            max_frames=args.max_frames,
            start_sec=args.start_sec,
            duration_sec=args.duration_sec,
        )
    elif args.images:
        prepare_from_images(
            Path(args.images),
            frames_dir=WORK_FRAMES_DIR,
            manifest_path=FRAMES_MANIFEST_PATH,
            max_side=args.max_side,
            max_frames=args.max_frames,
        )
    else:
        raise ValueError("Provide one of --youtube <url>, --video <path>, or --images <dir>.")

    client = LocalOllamaClient(base_url=args.ollama_url, think=args.think)

    if args.analysis_type == "functional":
        run_functional_map_stage(
            client=client,
            model=args.map_model,
            frames_dir=WORK_FRAMES_DIR,
            manifest_path=FRAMES_MANIFEST_PATH,
            observations_path=FUNCTIONAL_OBSERVATIONS_PATH,
            preset=args.preset,
            custom_prompt=args.custom_prompt,
            track_criteria=args.track_criteria,
            reset=args.reset,
        )
        run_functional_reduce_stage(
            client=client,
            model=args.reduce_model,
            observations_path=FUNCTIONAL_OBSERVATIONS_PATH,
            output_dir=OUTPUT_DIR,
            output_name=args.out_name,
            temperature=args.temperature,
        )
        return 0

    run_map_stage(
        client=client,
        model=args.map_model,
        frames_dir=WORK_FRAMES_DIR,
        manifest_path=FRAMES_MANIFEST_PATH,
        observations_path=OBSERVATIONS_PATH,
        window_size=args.window_size,
        reset=args.reset,
    )
    run_reduce_stage(
        client=client,
        model=args.reduce_model,
        observations_path=OBSERVATIONS_PATH,
        output_dir=OUTPUT_DIR,
        mode=args.mode,
        output_name=args.out_name,
        temperature=args.temperature,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    cfg = load_runtime_config()
    parser = argparse.ArgumentParser(
        prog="pipeline.py",
        description=f"Local VLM Pipeline v{APP_VERSION} (Storytelling default, Functional Visual Analytics + Tracking, and Material 3 GUI).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"Local VLM Pipeline v{APP_VERSION}",
    )
    parser.add_argument(
        "--ollama-url",
        default=OLLAMA_BASE_URL,
        help=f"Local Ollama URL (default: {OLLAMA_BASE_URL})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # check
    p_check = sub.add_parser("check", help="Verify local Ollama, models, ffmpeg, yt-dlp, and config.")
    p_check.set_defaults(func=_cmd_check)

    # gui
    p_gui = sub.add_parser("gui", help="Launch the local Google Material 3 HTML web GUI.")
    p_gui.add_argument("--host", default=DEFAULT_GUI_HOST, help="Bind host (use 0.0.0.0 for LAN/iPhone access)")
    p_gui.add_argument("--port", type=int, default=DEFAULT_GUI_PORT)
    p_gui.add_argument("--pin", default=None, help="Optional PIN passcode to protect remote/LAN access")
    p_gui.set_defaults(func=_cmd_gui)

    # export-pages
    p_exp = sub.add_parser("export-pages", help="Export static Material 3 Results Viewer to docs/ for GitHub Pages.")
    p_exp.add_argument("--max-frames", type=int, default=None, help="Optional max number of frames to include in docs/frames/")
    p_exp.set_defaults(func=_cmd_export_pages)

    # track (local offline YOLO11 + ByteTrack)
    p_trk = sub.add_parser("track", help="Run fast 100% local YOLO11 + ByteTrack vehicle/pedestrian detection & tracking.")
    p_trk.add_argument("--video", default=None, help="Optional source video for smooth high-fps ByteTrack continuity")
    p_trk.add_argument("--track-criteria", default=cfg.get("track_criteria", "vehicle turning right"))
    p_trk.add_argument("--out-name", default="cv_tracking_report")
    p_trk.add_argument("--imgsz", type=int, default=960)
    p_trk.add_argument("--conf", type=float, default=0.16)
    p_trk.set_defaults(func=_cmd_track)

    # fetch-youtube
    p_yt = sub.add_parser("fetch-youtube", help="Download a public YouTube video/clip locally to input/videos/.")
    p_yt.add_argument("url", help="YouTube video URL")
    p_yt.add_argument("--output-dir", default=str(INPUT_VIDEOS_DIR))
    p_yt.add_argument("--max-height", type=int, default=720)
    p_yt.add_argument("--start", default=None, help="Optional clip start (e.g. 00:00:00 or 10)")
    p_yt.add_argument("--end", default=None, help="Optional clip end (e.g. 00:00:30 or 40)")
    p_yt.add_argument("--overwrite", action="store_true")
    p_yt.set_defaults(func=_cmd_fetch_youtube)

    # prepare
    p_prep = sub.add_parser("prepare", help="Stage 1: Prepare chronological resized frames (configurable FPS).")
    group = p_prep.add_mutually_exclusive_group(required=True)
    group.add_argument("--images", help="Directory of input images")
    group.add_argument("--video", help="Path to local video file")
    p_prep.add_argument(
        "--fps",
        type=float,
        default=None,
        help=f"Frames per second to extract (default from config: {cfg.get('fps', DEFAULT_FPS)} fps)",
    )
    p_prep.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Optional seconds between frames (overrides default when --fps is omitted)",
    )
    p_prep.add_argument("--scene-threshold", type=float, default=None)
    p_prep.add_argument("--max-side", type=int, default=int(cfg.get("max_side", DEFAULT_MAX_SIDE)))
    p_prep.add_argument("--max-frames", type=int, default=None)
    p_prep.add_argument("--start-sec", type=float, default=None)
    p_prep.add_argument("--duration-sec", type=float, default=None)
    p_prep.set_defaults(func=_cmd_prepare)

    # map (story default)
    p_map = sub.add_parser("map", help="Stage 2 (Story): Factual Map into work/observations.jsonl (resumable).")
    p_map.add_argument("--model", default=cfg.get("map_model", DEFAULT_MAP_MODEL))
    p_map.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    p_map.add_argument("--reset", action="store_true")
    p_map.add_argument("--think", action="store_true")
    p_map.set_defaults(func=_cmd_map)

    # reduce (story default)
    p_red = sub.add_parser("reduce", help="Stage 3 & 4 (Story): Synthesize English narrative/script + JSON.")
    p_red.add_argument("--model", default=cfg.get("reduce_model", DEFAULT_REDUCE_MODEL))
    p_red.add_argument("--mode", choices=["story", "script", "event_log"], default="story")
    p_red.add_argument("--out-name", default="story")
    p_red.add_argument("--temperature", type=float, default=0.25)
    p_red.add_argument("--think", action="store_true")
    p_red.set_defaults(func=_cmd_reduce)

    # functional-map
    p_fmap = sub.add_parser("functional-map", help="Stage 2 (Functional): Counts, violations, bbox & target tracking.")
    p_fmap.add_argument("--model", default=cfg.get("map_model", DEFAULT_MAP_MODEL))
    p_fmap.add_argument("--preset", choices=list(FUNCTIONAL_PRESETS.keys()), default="urban_traffic")
    p_fmap.add_argument("--track-criteria", default=cfg.get("track_criteria", "vehicle turning right"))
    p_fmap.add_argument("--custom-prompt", default=cfg.get("custom_prompt", ""))
    p_fmap.add_argument("--reset", action="store_true")
    p_fmap.add_argument("--think", action="store_true")
    p_fmap.set_defaults(func=_cmd_functional_map)

    # functional-reduce
    p_fred = sub.add_parser("functional-reduce", help="Stage 3 & 4 (Functional): KPI report, tracks & validated JSON.")
    p_fred.add_argument("--model", default=cfg.get("reduce_model", DEFAULT_REDUCE_MODEL))
    p_fred.add_argument("--out-name", default="functional_report")
    p_fred.add_argument("--temperature", type=float, default=0.2)
    p_fred.add_argument("--think", action="store_true")
    p_fred.set_defaults(func=_cmd_functional_reduce)

    # run (end-to-end)
    p_run = sub.add_parser("run", help="End-to-end: Prepare -> Map -> Reduce (Story default or Functional).")
    rgroup = p_run.add_mutually_exclusive_group(required=True)
    rgroup.add_argument("--youtube", help="Public YouTube URL (downloaded locally first)")
    rgroup.add_argument("--video", help="Local video file path")
    rgroup.add_argument("--images", help="Local image directory path")
    p_run.add_argument("--analysis-type", choices=["story", "functional"], default="story")
    p_run.add_argument("--preset", choices=list(FUNCTIONAL_PRESETS.keys()), default="urban_traffic")
    p_run.add_argument("--track-criteria", default=cfg.get("track_criteria", "vehicle turning right"))
    p_run.add_argument("--custom-prompt", default=cfg.get("custom_prompt", ""))
    p_run.add_argument("--max-height", type=int, default=720)
    p_run.add_argument("--yt-start", default=None)
    p_run.add_argument("--yt-end", default=None)
    p_run.add_argument("--fps", type=float, default=None, help=f"Frames per second (default: {cfg.get('fps', DEFAULT_FPS)})")
    p_run.add_argument("--interval", type=float, default=None)
    p_run.add_argument("--scene-threshold", type=float, default=None)
    p_run.add_argument("--max-side", type=int, default=int(cfg.get("max_side", DEFAULT_MAX_SIDE)))
    p_run.add_argument("--max-frames", type=int, default=int(cfg.get("max_frames", 10)))
    p_run.add_argument("--start-sec", type=float, default=None)
    p_run.add_argument("--duration-sec", type=float, default=None)
    p_run.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    p_run.add_argument("--map-model", default=cfg.get("map_model", DEFAULT_MAP_MODEL))
    p_run.add_argument("--reduce-model", default=cfg.get("reduce_model", DEFAULT_REDUCE_MODEL))
    p_run.add_argument("--mode", choices=["story", "script", "event_log"], default="story")
    p_run.add_argument("--out-name", default="story")
    p_run.add_argument("--temperature", type=float, default=0.25)
    p_run.add_argument("--reset", action="store_true")
    p_run.add_argument("--think", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
