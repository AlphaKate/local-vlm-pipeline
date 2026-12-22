"""Acceptance tests covering privacy, frame prep, Map resume/idempotency, and Reduce JSON validation."""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from config import APP_VERSION, DEFAULT_FPS, DEFAULT_INTERVAL_SEC, VERSION_PATH, find_ffmpeg
from gui_server import create_server
from src.cv_tracker import classify_maneuver
from src.export_pages import export_static_pages
from src.functional_stage import (
    load_functional_observations,
    run_functional_map_stage,
    run_functional_reduce_stage,
)
from src.map_stage import load_existing_observations, run_map_stage
from src.ollama_client import (
    LocalPrivacyError,
    strip_thinking_and_extract_json,
    validate_local_url,
)
from src.prepare_frames import prepare_from_images, prepare_from_video
from src.reduce_stage import run_reduce_stage
from src.schemas import (
    FunctionalMapResponse,
    FunctionalReduceModelResponse,
    FunctionalReportOutput,
    MapModelResponse,
    ReduceModelResponse,
    StructuredStoryOutput,
)


class FakeOllamaClient:
    """Offline mock client to test Resume/Idempotency and Reduce JSON validation deterministically."""

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls: int = 0
        self.fail_on_call = fail_on_call

    def ensure_model_available(self, model: str) -> None:
        return None

    def chat_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model,
        image_paths=None,
        temperature: float = 0.1,
        num_predict: int = 768,
        max_retries: int = 2,
    ):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("Simulated interruption mid-run")

        if response_model is MapModelResponse:
            img_name = image_paths[0].name if image_paths else "unknown"
            resp = MapModelResponse(
                setting=f"Indoor test scene for {img_name}",
                subjects=["red square"],
                objects=["blue banner"],
                actions=["appears centered"],
                visible_text=[f"FRAME {img_name}"],
                factual_summary=f"A red square is visible on a blue banner in {img_name}.",
                uncertainties=[],
            )
            return resp, 0.12

        if response_model is ReduceModelResponse:
            resp = ReduceModelResponse(
                title="Test Sequence Story",
                summary="A two-frame visual sequence showing a red square on a blue banner.",
                narrative=(
                    "In [0001], a red square appears on a blue banner labeled FRAME 0001.jpg. "
                    "In [0002], the red square continues to appear on the blue banner labeled FRAME 0002.jpg."
                ),
                scenes=[
                    {
                        "scene_number": 1,
                        "frame_ids": ["0001", "0002"],
                        "time_range": "00:00-00:02",
                        "heading": "Opening Sequence",
                        "text": "The red square remains visible across frames [0001] and [0002].",
                        "observed_elements": ["red square", "blue banner"],
                    }
                ],
                grounded_entities=["red square", "blue banner"],
                grounded_visible_text=["FRAME 0001.jpg", "FRAME 0002.jpg"],
                speculations=[],
            )
            return resp, 0.15

        raise AssertionError(f"Unexpected response_model: {response_model}")


def _make_sample_image(path: Path, size: tuple[int, int], label: str) -> None:
    img = Image.new("RGB", size, color=(30, 80, 160))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 140, 140], fill=(220, 40, 40))
    draw.text((50, 160), label, fill=(255, 255, 255))
    img.save(path)


def test_local_privacy_enforcement() -> None:
    assert validate_local_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert validate_local_url("http://localhost:11434/") == "http://localhost:11434"
    with pytest.raises(LocalPrivacyError):
        validate_local_url("https://api.openai.com/v1")
    with pytest.raises(LocalPrivacyError):
        validate_local_url("http://192.168.1.50:11434")


def test_strip_thinking_and_extract_json() -> None:
    raw = '<think>reasoning here</think>\n```json\n{"a": 1}\n```'
    assert strip_thinking_and_extract_json(raw) == '{"a": 1}'


def test_prepare_images_natural_order_and_resize(tmp_path: Path) -> None:
    src_dir = tmp_path / "input_imgs"
    src_dir.mkdir()
    _make_sample_image(src_dir / "img10.png", (1600, 900), "TEN")
    _make_sample_image(src_dir / "img2.png", (1200, 800), "TWO")

    frames_dir = tmp_path / "work" / "frames"
    manifest_path = tmp_path / "work" / "frames_manifest.json"
    manifest = prepare_from_images(
        src_dir,
        frames_dir=frames_dir,
        manifest_path=manifest_path,
        max_side=512,
    )

    assert manifest.frame_count == 2
    assert manifest.frames[0].frame_id == "0001"
    assert Path(manifest.frames[0].source_path).name == "img2.png"
    assert Path(manifest.frames[1].source_path).name == "img10.png"
    assert max(manifest.frames[0].width, manifest.frames[0].height) == 512
    assert max(manifest.frames[1].width, manifest.frames[1].height) == 512


def test_map_resume_idempotent_no_duplicates_and_reduce_json(tmp_path: Path) -> None:
    src_dir = tmp_path / "imgs"
    src_dir.mkdir()
    _make_sample_image(src_dir / "1.png", (400, 300), "ONE")
    _make_sample_image(src_dir / "2.png", (400, 300), "TWO")

    frames_dir = tmp_path / "work" / "frames"
    manifest_path = tmp_path / "work" / "frames_manifest.json"
    obs_path = tmp_path / "work" / "observations.jsonl"
    out_dir = tmp_path / "output"

    prepare_from_images(src_dir, frames_dir=frames_dir, manifest_path=manifest_path, max_side=512)

    # First run: fails on 2nd frame -> 1st frame must still be persisted
    failing_client = FakeOllamaClient(fail_on_call=2)
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        run_map_stage(
            client=failing_client,
            model="qwen3-vl:4b",
            frames_dir=frames_dir,
            manifest_path=manifest_path,
            observations_path=obs_path,
        )
    assert len(load_existing_observations(obs_path)) == 1

    # Second run: resumes from frame 2 -> only 1 new call, 2 total lines, 0 duplicates
    resuming_client = FakeOllamaClient()
    records = run_map_stage(
        client=resuming_client,
        model="qwen3-vl:4b",
        frames_dir=frames_dir,
        manifest_path=manifest_path,
        observations_path=obs_path,
    )
    assert resuming_client.calls == 1
    assert len(records) == 2
    raw_lines = [ln for ln in obs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(raw_lines) == 2

    # Third run: completely idempotent -> 0 VLM calls
    noop_client = FakeOllamaClient()
    run_map_stage(
        client=noop_client,
        model="qwen3-vl:4b",
        frames_dir=frames_dir,
        manifest_path=manifest_path,
        observations_path=obs_path,
    )
    assert noop_client.calls == 0

    # Reduce stage: validates structured English JSON + Markdown output
    reduce_client = FakeOllamaClient()
    output, md_path, json_path = run_reduce_stage(
        client=reduce_client,
        model="qwen3-vl:4b",
        observations_path=obs_path,
        output_dir=out_dir,
        mode="story",
        output_name="test_story",
    )
    assert md_path.is_file()
    assert json_path.is_file()
    validated = StructuredStoryOutput.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert validated.language == "en"
    assert validated.source_frame_ids == ["0001", "0002"]
    assert output.title == "Test Sequence Story"


def test_prepare_from_video_with_ffmpeg(tmp_path: Path) -> None:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("ffmpeg not installed")

    video_path = tmp_path / "sample.mp4"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=4:size=640x360:rate=10",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    manifest = prepare_from_video(
        video_path,
        frames_dir=tmp_path / "work" / "frames",
        manifest_path=tmp_path / "work" / "frames_manifest.json",
        interval_sec=2.0,
        max_side=320,
    )
    assert manifest.source_type == "video"
    assert manifest.frame_count >= 2
    assert manifest.frames[0].timestamp_sec == 0.0
    assert manifest.frames[1].timestamp_sec == 2.0
    assert max(manifest.frames[0].width, manifest.frames[0].height) == 320


class FakeFunctionalOllamaClient:
    """Offline mock testing cross-frame vehicle tracking continuity and KPI aggregation."""

    def __init__(self) -> None:
        self.calls = 0

    def ensure_model_available(self, model: str) -> None:
        return None

    def chat_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model,
        image_paths=None,
        temperature: float = 0.1,
        num_predict: int = 2048,
        max_retries: int = 2,
    ):
        self.calls += 1
        if response_model is FunctionalMapResponse:
            # Frame 1: white sedan starts turning right; Frame 2: moves slightly right without explicit ID
            if "0001" in user_prompt:
                return (
                    FunctionalMapResponse(
                        vehicle_count=5,
                        pedestrian_count=3,
                        detected_objects=[
                            {
                                "label": "white sedan",
                                "category": "vehicle",
                                "color": "white",
                                "maneuver": "turning_right",
                                "bbox_1000": [400, 500, 480, 570],
                                "is_target": True,
                            }
                        ],
                        traffic_violations=[
                            {
                                "violation_type": "crosswalk_obstruction",
                                "vehicle_description": "dark SUV stopped on crosswalk",
                                "evidence": "Vehicle sits over painted white stripes.",
                                "confidence": "medium",
                                "bbox_1000": [200, 300, 300, 380],
                            }
                        ],
                        tracked_targets=[
                            {
                                "track_id": "TRK-1",
                                "description": "white sedan",
                                "matched_criteria": "vehicle turning right",
                                "status": "newly_matched",
                                "maneuver": "turning_right",
                                "bbox_1000": [400, 500, 480, 570],
                            }
                        ],
                        custom_findings=["5 cars and 3 pedestrians observed; 1 car turning right."],
                        frame_summary="Urban intersection with 5 vehicles and 3 pedestrians.",
                        uncertainties=[],
                    ),
                    0.1,
                )
            return (
                FunctionalMapResponse(
                    vehicle_count=7,
                    pedestrian_count=4,
                    detected_objects=[
                        {
                            "label": "white sedan",
                            "category": "vehicle",
                            "color": "white",
                            "maneuver": "turning_right",
                            "bbox_1000": [450, 515, 530, 585],
                            "is_target": True,
                        }
                    ],
                    traffic_violations=[],
                    tracked_targets=[
                        {
                            # Intentionally omit TRK-1 to verify spatial matcher preserves TRK-1!
                            "track_id": "",
                            "description": "white sedan",
                            "matched_criteria": "vehicle turning right",
                            "status": "continuing",
                            "maneuver": "turning_right",
                            "bbox_1000": [450, 515, 530, 585],
                        }
                    ],
                    custom_findings=["White sedan continued moving right through the intersection."],
                    frame_summary="7 vehicles and 4 pedestrians; white sedan continues right turn.",
                    uncertainties=[],
                ),
                0.1,
            )

        if response_model is FunctionalReduceModelResponse:
            return (
                FunctionalReduceModelResponse(
                    title="Urban Traffic Monitoring Report",
                    executive_summary="Monitored 2 sequential 1fps frames with 1 tracked right-turning white sedan.",
                    key_findings=["Peak vehicles: 7", "1 crosswalk obstruction flagged in frame 0001"],
                    recommendations=["Review frame 0001 crosswalk stop line."],
                    speculations_and_limits=["Local VLM visual estimates at 1fps."],
                ),
                0.1,
            )
        raise AssertionError(f"Unexpected response_model: {response_model}")


def test_default_interval_is_one_second() -> None:
    assert DEFAULT_FPS == 4.0
    assert DEFAULT_INTERVAL_SEC == 0.25


def test_functional_urban_analytics_tracking_and_resume(tmp_path: Path) -> None:
    src_dir = tmp_path / "imgs"
    src_dir.mkdir()
    _make_sample_image(src_dir / "1.png", (400, 300), "F1")
    _make_sample_image(src_dir / "2.png", (400, 300), "F2")

    frames_dir = tmp_path / "work" / "frames"
    manifest_path = tmp_path / "work" / "frames_manifest.json"
    obs_path = tmp_path / "work" / "functional_observations.jsonl"
    out_dir = tmp_path / "output"

    prepare_from_images(src_dir, frames_dir=frames_dir, manifest_path=manifest_path, max_side=512)

    client = FakeFunctionalOllamaClient()
    records = run_functional_map_stage(
        client=client,
        model="qwen2.5vl:3b",
        frames_dir=frames_dir,
        manifest_path=manifest_path,
        observations_path=obs_path,
        preset="urban_traffic",
        track_criteria="vehicle turning right",
    )
    assert len(records) == 2
    assert records[0].tracked_targets[0].track_id == "TRK-1"
    # Spatial continuity matcher must keep TRK-1 on frame 2 even though model returned blank ID!
    assert records[1].tracked_targets[0].track_id == "TRK-1"
    assert records[1].tracked_targets[0].status == "continuing"

    # Idempotent resume: second call must execute 0 VLM calls
    noop_client = FakeFunctionalOllamaClient()
    run_functional_map_stage(
        client=noop_client,
        model="qwen2.5vl:3b",
        frames_dir=frames_dir,
        manifest_path=manifest_path,
        observations_path=obs_path,
        preset="urban_traffic",
        track_criteria="vehicle turning right",
    )
    assert noop_client.calls == 0
    assert len(load_functional_observations(obs_path)) == 2

    # Reduce KPIs & validated JSON report
    report, md_path, json_path = run_functional_reduce_stage(
        client=client,
        model="qwen2.5vl:3b",
        observations_path=obs_path,
        output_dir=out_dir,
        output_name="urban_test",
    )
    assert md_path.is_file()
    assert json_path.is_file()
    validated = FunctionalReportOutput.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert validated.avg_vehicle_count == 6.0
    assert validated.peak_vehicle_count == 7
    assert validated.avg_pedestrian_count == 3.5
    assert validated.peak_pedestrian_count == 4
    assert validated.total_violation_events == 1
    assert len(validated.tracks) == 1
    assert validated.tracks[0].track_id == "TRK-1"
    assert validated.tracks[0].frame_count == 2
    assert report.title == "Urban Traffic Monitoring Report"


def test_local_material3_gui_server_routes() -> None:
    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Local VLM Studio" in html

        with opener.open(f"http://127.0.0.1:{port}/assets/styles.css", timeout=5) as resp:
            css = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "--md-sys-color-primary" in css

        with opener.open(f"http://127.0.0.1:{port}/api/state", timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert payload["version"] == APP_VERSION
            assert "config" in payload
            assert "presets" in payload
            assert "urban_traffic" in payload["presets"]
    finally:
        server.shutdown()
        server.server_close()


def test_semantic_version_consistency() -> None:
    file_ver = VERSION_PATH.read_text(encoding="utf-8").strip()
    assert file_ver == APP_VERSION
    parts = APP_VERSION.split(".")
    assert len(parts) == 3 and all(p.isdigit() for p in parts)


def test_gui_server_pin_protection() -> None:
    server = create_server(host="127.0.0.1", port=0, pin="4321")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        # Without PIN, /api/state must return 401
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(f"http://127.0.0.1:{port}/api/state", timeout=5)
        assert exc_info.value.code == 401

        # With valid X-App-Pin header, /api/state succeeds
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/state",
            headers={"X-App-Pin": "4321"},
        )
        with opener.open(req, timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["version"] == APP_VERSION
    finally:
        server.shutdown()
        server.server_close()


def test_export_static_pages_snapshot(tmp_path: Path) -> None:
    src_dir = tmp_path / "imgs"
    src_dir.mkdir()
    _make_sample_image(src_dir / "1.png", (400, 300), "F1")

    frames_dir = tmp_path / "work" / "frames"
    manifest_path = tmp_path / "work" / "frames_manifest.json"
    obs_path = tmp_path / "work" / "functional_observations.jsonl"
    out_dir = tmp_path / "output"
    docs_dir = tmp_path / "docs"

    prepare_from_images(src_dir, frames_dir=frames_dir, manifest_path=manifest_path, max_side=512)
    client = FakeFunctionalOllamaClient()
    run_functional_map_stage(
        client=client,
        model="qwen2.5vl:3b",
        frames_dir=frames_dir,
        manifest_path=manifest_path,
        observations_path=obs_path,
        preset="urban_traffic",
        track_criteria="vehicle turning right",
    )
    run_functional_reduce_stage(
        client=client,
        model="qwen2.5vl:3b",
        observations_path=obs_path,
        output_dir=out_dir,
        output_name="demo_urban",
    )

    export_static_pages(
        docs_dir=docs_dir,
        frames_dir=frames_dir,
        manifest_path=manifest_path,
        story_obs_path=tmp_path / "none.jsonl",
        func_obs_path=obs_path,
        output_dir=out_dir,
        runs_dir=tmp_path / "empty_runs",
    )

    assert (docs_dir / ".nojekyll").is_file()
    assert (docs_dir / "index.html").is_file()
    assert "window.STATIC_SNAPSHOT = true;" in (docs_dir / "index.html").read_text(encoding="utf-8")
    assert (docs_dir / "frames" / "0001.jpg").is_file()
    assert (docs_dir / "data" / "outputs" / "demo_urban.json").is_file()
    state = json.loads((docs_dir / "data" / "state.json").read_text(encoding="utf-8"))
    assert state["static_snapshot"] is True
    assert state["version"] == APP_VERSION
    assert len(state["functional_observations"]) == 1


def test_cv_tracker_geometric_maneuver_classification() -> None:
    # Driving UP (decreasing Y) then turning RIGHT (increasing X) -> clockwise right turn
    assert classify_maneuver([(500, 700), (500, 600), (500, 500), (600, 500), (700, 500)]) == "turning_right"
    # Driving UP then turning LEFT (decreasing X) -> counter-clockwise left turn
    assert classify_maneuver([(500, 700), (500, 600), (500, 500), (400, 500), (300, 500)]) == "turning_left"
    # Driving straight DOWN
    assert classify_maneuver([(300, 200), (300, 300), (300, 400), (300, 500)]) == "straight"
    # Barely moving -> stopped
    assert classify_maneuver([(400, 400), (403, 402), (404, 403)]) == "stopped"
