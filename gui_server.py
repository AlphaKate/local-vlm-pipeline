"""Local Material 3 HTML GUI Server (100% local, zero extra dependencies)."""

from __future__ import annotations

import hmac
import json
import mimetypes
import socket
import threading
import traceback
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from config import (
    APP_VERSION,
    DEFAULT_GUI_HOST,
    DEFAULT_GUI_PORT,
    FRAMES_MANIFEST_PATH,
    FUNCTIONAL_OBSERVATIONS_PATH,
    INPUT_IMAGES_DIR,
    INPUT_VIDEOS_DIR,
    OBSERVATIONS_PATH,
    OLLAMA_BASE_URL,
    OUTPUT_DIR,
    VIDEO_EXTENSIONS,
    WEB_DIR,
    WORK_FRAMES_DIR,
    ensure_directories,
    find_ffmpeg,
    load_runtime_config,
    save_runtime_config,
)
from src.export_pages import RUNS_DIR, list_archived_runs
from src.functional_stage import (
    FUNCTIONAL_PRESETS,
    load_functional_observations,
    run_functional_map_stage,
    run_functional_reduce_stage,
)
from src.map_stage import load_existing_observations, run_map_stage
from src.ollama_client import LocalOllamaClient
from src.prepare_frames import prepare_from_images, prepare_from_video
from src.reduce_stage import run_reduce_stage
from src.youtube_fetcher import download_youtube_video


class PipelineJobManager:
    """Thread-safe background job tracker for non-blocking GUI pipeline execution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "progress": 0,
            "total": 0,
            "logs": [],
            "error": None,
            "last_analysis_type": None,
            "last_output_name": None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "logs": list(self._state["logs"][-120:]),
            }

    def log(self, message: str, *, stage: str | None = None, progress: int | None = None, total: int | None = None) -> None:
        with self._lock:
            self._state["logs"].append(message)
            if stage is not None:
                self._state["stage"] = stage
            if progress is not None:
                self._state["progress"] = progress
            if total is not None:
                self._state["total"] = total

    def start(self, target_fn, *args, **kwargs) -> bool:
        with self._lock:
            if self._state["running"]:
                return False
            self._state = {
                "running": True,
                "stage": "starting",
                "progress": 0,
                "total": 0,
                "logs": ["[gui] Starting local pipeline job..."],
                "error": None,
                "last_analysis_type": None,
                "last_output_name": None,
            }

        def runner() -> None:
            try:
                result = target_fn(*args, **kwargs)
                with self._lock:
                    self._state["running"] = False
                    self._state["stage"] = "done"
                    if isinstance(result, dict):
                        self._state["last_analysis_type"] = result.get("analysis_type")
                        self._state["last_output_name"] = result.get("output_name")
                    self._state["logs"].append("[gui] Job completed successfully.")
            except Exception as exc:
                tb = traceback.format_exc()
                with self._lock:
                    self._state["running"] = False
                    self._state["stage"] = "error"
                    self._state["error"] = str(exc)
                    self._state["logs"].append(f"[error] {exc}")
                    self._state["logs"].append(tb.splitlines()[-1] if tb else "")

        thread = threading.Thread(target=runner, daemon=True)
        thread.start()
        return True


JOB_MANAGER = PipelineJobManager()


def _safe_child(base_dir: Path, filename: str) -> Path | None:
    """Resolve a single filename strictly inside base_dir (blocks directory traversal)."""
    clean = Path(unquote(filename)).name
    if not clean or clean in {".", ".."}:
        return None
    candidate = (base_dir / clean).resolve()
    try:
        candidate.relative_to(base_dir.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def _collect_state(ollama_url: str = OLLAMA_BASE_URL) -> dict[str, Any]:
    ensure_directories()
    models: list[str] = []
    ollama_ok = False
    try:
        client = LocalOllamaClient(base_url=ollama_url, timeout_sec=5)
        models = client.list_models()
        ollama_ok = True
    except Exception:
        pass

    videos = sorted(
        [p.name for p in INPUT_VIDEOS_DIR.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
    )
    images_count = sum(1 for p in INPUT_IMAGES_DIR.iterdir() if p.is_file()) if INPUT_IMAGES_DIR.is_dir() else 0

    manifest = None
    if FRAMES_MANIFEST_PATH.is_file():
        try:
            manifest = json.loads(FRAMES_MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            manifest = None

    story_obs: list[dict[str, Any]] = []
    if OBSERVATIONS_PATH.is_file():
        try:
            obs_map = load_existing_observations(OBSERVATIONS_PATH)
            story_obs = [r.model_dump() for r in sorted(obs_map.values(), key=lambda x: x.frame_ids[0])]
        except Exception:
            story_obs = []

    func_obs: list[dict[str, Any]] = []
    if FUNCTIONAL_OBSERVATIONS_PATH.is_file():
        try:
            fmap = load_functional_observations(FUNCTIONAL_OBSERVATIONS_PATH)
            func_obs = [r.model_dump() for r in sorted(fmap.values(), key=lambda x: x.frame_id)]
        except Exception:
            func_obs = []

    outputs: list[dict[str, Any]] = []
    if OUTPUT_DIR.is_dir():
        for js_file in sorted(OUTPUT_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(js_file.read_text(encoding="utf-8"))
                outputs.append(
                    {
                        "name": js_file.stem,
                        "json_file": js_file.name,
                        "md_file": f"{js_file.stem}.md" if (OUTPUT_DIR / f"{js_file.stem}.md").is_file() else None,
                        "analysis_type": data.get("analysis_type", "story"),
                        "mode": data.get("mode", data.get("preset", "story")),
                        "title": data.get("title", js_file.stem),
                        "created_at": data.get("created_at", ""),
                    }
                )
            except Exception:
                continue

    return {
        "version": APP_VERSION,
        "health": {
            "ollama_ok": ollama_ok,
            "ollama_url": ollama_url,
            "models": models,
            "ffmpeg": bool(find_ffmpeg()),
        },
        "config": load_runtime_config(),
        "presets": FUNCTIONAL_PRESETS,
        "inputs": {
            "videos": videos,
            "images_count": images_count,
        },
        "runs": list_archived_runs(),
        "manifest": manifest,
        "story_observations": story_obs,
        "functional_observations": func_obs,
        "outputs": outputs,
        "job": JOB_MANAGER.snapshot(),
    }


def _execute_prepare(params: dict[str, Any]) -> dict[str, Any]:
    source_type = params.get("source_type", "video")
    fps_raw = params.get("fps")
    interval_raw = params.get("interval_sec")
    if fps_raw not in (None, "", 0, "0"):
        fps = float(fps_raw)
        interval_sec = round(1.0 / fps, 4)
    else:
        interval_sec = float(interval_raw or 0.25)
        fps = round(1.0 / interval_sec, 4)
    max_side = int(params.get("max_side", 640))
    max_frames_raw = params.get("max_frames")
    max_frames = int(max_frames_raw) if max_frames_raw not in (None, "", 0, "0") else None

    save_runtime_config(
        {
            "fps": fps,
            "interval_sec": interval_sec,
            "max_side": max_side,
            "max_frames": max_frames or 60,
        }
    )

    if source_type == "youtube":
        yt_url = (params.get("youtube_url") or "").strip()
        if not yt_url:
            raise ValueError("Please enter a YouTube URL.")
        JOB_MANAGER.log(f"[youtube] Downloading local clip from {yt_url}...", stage="downloading")
        video_path = download_youtube_video(
            yt_url,
            output_dir=INPUT_VIDEOS_DIR,
            max_height=720,
            start_time=params.get("yt_start") or None,
            end_time=params.get("yt_end") or None,
        )
        JOB_MANAGER.log(f"[prepare] Extracting frames at {fps} fps from {video_path.name}...", stage="preparing")
        manifest = prepare_from_video(
            video_path,
            fps=fps,
            max_side=max_side,
            max_frames=max_frames,
        )
    elif source_type == "images":
        JOB_MANAGER.log("[prepare] Sorting and resizing local images from input/images/...", stage="preparing")
        manifest = prepare_from_images(
            INPUT_IMAGES_DIR,
            max_side=max_side,
            max_frames=max_frames,
        )
    else:
        video_name = (params.get("video_file") or "").strip()
        video_path = _safe_child(INPUT_VIDEOS_DIR, video_name) if video_name else None
        if video_path is None:
            raise ValueError("Select a valid local video file from input/videos/.")
        JOB_MANAGER.log(
            f"[prepare] Extracting frames at {fps} fps (max {max_frames or 'all'}) from {video_path.name}...",
            stage="preparing",
        )
        manifest = prepare_from_video(
            video_path,
            fps=fps,
            max_side=max_side,
            max_frames=max_frames,
        )

    JOB_MANAGER.log(
        f"[prepare] Ready: {manifest.frame_count} frames extracted at {fps} fps.",
        stage="prepared",
        progress=manifest.frame_count,
        total=manifest.frame_count,
    )
    return {"analysis_type": "prepare", "output_name": None}


def _execute_full_run(params: dict[str, Any], ollama_url: str = OLLAMA_BASE_URL) -> dict[str, Any]:
    analysis_type = params.get("analysis_type", "story")
    map_model = params.get("map_model") or load_runtime_config()["map_model"]
    reduce_model = params.get("reduce_model") or map_model
    reset = bool(params.get("reset", False))
    prepare_first = bool(params.get("prepare_first", True))

    save_runtime_config(
        {
            "interval_sec": float(params.get("interval_sec", 1.0)),
            "max_side": int(params.get("max_side", 768)),
            "max_frames": int(params.get("max_frames") or 10),
            "map_model": map_model,
            "reduce_model": reduce_model,
            "analysis_type": analysis_type,
            "story_mode": params.get("story_mode", "story"),
            "functional_preset": params.get("functional_preset", "urban_traffic"),
            "custom_prompt": params.get("custom_prompt", ""),
            "track_criteria": params.get("track_criteria", ""),
        }
    )

    if prepare_first or not FRAMES_MANIFEST_PATH.is_file():
        _execute_prepare(params)

    client = LocalOllamaClient(base_url=ollama_url, think=False)

    if analysis_type == "functional":
        preset = params.get("functional_preset", "urban_traffic")
        custom_prompt = params.get("custom_prompt", "")
        track_criteria = params.get("track_criteria", "")
        manual_seeds = params.get("manual_seeds") or []
        out_name = (params.get("out_name") or f"functional_{preset}").strip()

        JOB_MANAGER.log(
            f"[functional-map] Running '{preset}' analysis (track='{track_criteria}') with {map_model}...",
            stage="map",
        )
        run_functional_map_stage(
            client=client,
            model=map_model,
            preset=preset,
            custom_prompt=custom_prompt,
            track_criteria=track_criteria,
            manual_seeds=manual_seeds,
            reset=reset,
            progress_cb=lambda cur, tot, msg: JOB_MANAGER.log(msg, stage="map", progress=cur, total=tot),
        )
        JOB_MANAGER.log("[functional-reduce] Aggregating metrics, violations, and tracks...", stage="reduce")
        run_functional_reduce_stage(
            client=client,
            model=reduce_model,
            output_name=out_name,
        )
        return {"analysis_type": "functional", "output_name": out_name}

    # Default: Storytelling mode (story / script / event_log)
    story_mode = params.get("story_mode", "story")
    out_name = (params.get("out_name") or f"local_{story_mode}").strip()
    JOB_MANAGER.log(f"[map] Analyzing frames factually with {map_model}...", stage="map")
    records = run_map_stage(
        client=client,
        model=map_model,
        reset=reset,
    )
    JOB_MANAGER.log(
        f"[reduce] Building English '{story_mode}' from {len(records)} frames with {reduce_model}...",
        stage="reduce",
        progress=len(records),
        total=len(records),
    )
    run_reduce_stage(
        client=client,
        model=reduce_model,
        mode=story_mode,
        output_name=out_name,
    )
    return {"analysis_type": "story", "output_name": out_name}


_PIN_GATE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <title>Local VLM Studio — Unlock</title>
  <style>
    body { margin:0; min-height:100vh; display:grid; place-items:center; background:#f0f4f9; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; color:#1f1f1f; padding:20px; }
    .card { width:100%; max-width:360px; background:#fff; border-radius:20px; padding:24px; box-shadow:0 2px 10px rgba(0,0,0,0.08); }
    h1 { margin:0 0 6px; font-size:1.25rem; }
    p { margin:0 0 18px; font-size:0.88rem; color:#5f6368; }
    input { width:100%; box-sizing:border-box; padding:12px 14px; font-size:16px; border:1px solid #c4c7c5; border-radius:12px; margin-bottom:12px; }
    button { width:100%; padding:12px; font-size:16px; font-weight:600; border:0; border-radius:999px; background:#0b57d0; color:#fff; cursor:pointer; }
    .err { color:#b3261e; font-size:0.82rem; margin-bottom:10px; }
  </style>
</head>
<body>
  <form class="card" method="POST" action="/auth">
    <h1>Local VLM Studio</h1>
    <p>Enter your session PIN to access this private local studio.</p>
    {ERROR}
    <input name="pin" type="password" inputmode="numeric" autocomplete="one-time-code" placeholder="Enter PIN" autofocus required />
    <button type="submit">Unlock</button>
  </form>
</body>
</html>
"""


def _detect_lan_ips() -> list[str]:
    """Return local IPv4 addresses reachable on the LAN (best-effort)."""
    ips: list[str] = []
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                ips.append(ip)
        finally:
            sock.close()
    except OSError:
        pass
    return ips


class LocalGuiHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the Material 3 GUI and local JSON API."""

    ollama_url: str = OLLAMA_BASE_URL
    access_pin: str | None = None

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return  # Keep terminal output clean

    def _is_authorized(self) -> bool:
        if not self.access_pin:
            return True
        header_pin = self.headers.get("X-App-Pin", "")
        if header_pin and hmac.compare_digest(header_pin, self.access_pin):
            return True
        cookie_hdr = self.headers.get("Cookie", "")
        if cookie_hdr:
            jar = SimpleCookie()
            jar.load(cookie_hdr)
            morsel = jar.get("vlm_pin")
            if morsel and hmac.compare_digest(morsel.value, self.access_pin):
                return True
        return False

    def _send_pin_gate(self, error: str = "") -> None:
        err_html = f'<div class="err">{error}</div>' if error else ""
        body = _PIN_GATE_HTML.replace("{ERROR}", err_html).encode("utf-8")
        self.send_response(HTTPStatus.UNAUTHORIZED if error else HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        ctype, _ = mimetypes.guess_type(str(path))
        if path.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif path.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif path.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif path.suffix == ".json":
            ctype = "application/json; charset=utf-8"
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if not self._is_authorized():
            if path.startswith("/api/"):
                self._send_json({"error": "PIN required"}, status=HTTPStatus.UNAUTHORIZED)
            else:
                self._send_pin_gate()
            return

        if path in {"/", "/index.html"}:
            self._send_file(WEB_DIR / "index.html")
            return
        if path.startswith("/assets/"):
            target = _safe_child(WEB_DIR, path[len("/assets/") :])
            if target:
                self._send_file(target)
                return
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if path.startswith("/frames/"):
            target = _safe_child(WORK_FRAMES_DIR, path[len("/frames/") :])
            if target:
                self._send_file(target)
                return
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if path.startswith("/runs/"):
            # /runs/<run_id>/frames/<file> or /runs/<run_id>/outputs/<file>
            parts = [p for p in path[len("/runs/") :].split("/") if p]
            if len(parts) == 3 and parts[1] in {"frames", "outputs"}:
                run_name = Path(unquote(parts[0])).name
                sub_dir = "frames" if parts[1] == "frames" else "output"
                base = (RUNS_DIR / run_name / sub_dir).resolve()
                try:
                    base.relative_to(RUNS_DIR.resolve())
                except ValueError:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                target = _safe_child(base, parts[2])
                if target:
                    self._send_file(target)
                    return
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if path == "/api/state":
            self._send_json(_collect_state(self.ollama_url))
            return
        if path == "/api/job":
            self._send_json(JOB_MANAGER.snapshot())
            return
        if path.startswith("/api/output/"):
            target = _safe_child(OUTPUT_DIR, path[len("/api/output/") :])
            if target:
                self._send_file(target)
                return
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/auth" and self.access_pin:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(max(0, length)).decode("utf-8", errors="replace")
            form = parse_qs(raw)
            submitted = (form.get("pin") or [""])[0].strip()
            if hmac.compare_digest(submitted, self.access_pin):
                self.send_response(HTTPStatus.SEE_OTHER)
                self.send_header("Set-Cookie", f"vlm_pin={self.access_pin}; Path=/; HttpOnly; SameSite=Lax")
                self.send_header("Location", "/")
                self.end_headers()
            else:
                self._send_pin_gate("Incorrect PIN. Please try again.")
            return

        if not self._is_authorized():
            self._send_json({"error": "PIN required"}, status=HTTPStatus.UNAUTHORIZED)
            return

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/config":
            updated = save_runtime_config(body)
            self._send_json({"config": updated})
            return

        if path == "/api/prepare":
            started = JOB_MANAGER.start(_execute_prepare, body)
            if not started:
                self._send_json({"error": "Another job is already running."}, status=HTTPStatus.CONFLICT)
                return
            self._send_json({"started": True, "job": JOB_MANAGER.snapshot()}, status=HTTPStatus.ACCEPTED)
            return

        if path == "/api/run":
            started = JOB_MANAGER.start(_execute_full_run, body, self.ollama_url)
            if not started:
                self._send_json({"error": "Another job is already running."}, status=HTTPStatus.CONFLICT)
                return
            self._send_json({"started": True, "job": JOB_MANAGER.snapshot()}, status=HTTPStatus.ACCEPTED)
            return

        self._send_json({"error": "Unknown API endpoint"}, status=HTTPStatus.NOT_FOUND)


def create_server(
    host: str = DEFAULT_GUI_HOST,
    port: int = DEFAULT_GUI_PORT,
    ollama_url: str = OLLAMA_BASE_URL,
    pin: str | None = None,
) -> ThreadingHTTPServer:
    ensure_directories()

    class BoundHandler(LocalGuiHandler):
        pass

    BoundHandler.ollama_url = ollama_url
    BoundHandler.access_pin = pin.strip() if pin else None
    return ThreadingHTTPServer((host, port), BoundHandler)


def serve_gui(
    host: str = DEFAULT_GUI_HOST,
    port: int = DEFAULT_GUI_PORT,
    ollama_url: str = OLLAMA_BASE_URL,
    pin: str | None = None,
) -> None:
    server = create_server(host=host, port=port, ollama_url=ollama_url, pin=pin)
    print(f"[gui] Local VLM Studio v{APP_VERSION} running on http://127.0.0.1:{port}", flush=True)
    if host == "0.0.0.0":
        for ip in _detect_lan_ips():
            print(f"[gui] LAN / iPhone URL (same Wi-Fi): http://{ip}:{port}", flush=True)
    if pin:
        print("[gui] PIN lock enabled for remote/LAN access.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[gui] Shutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    serve_gui()
