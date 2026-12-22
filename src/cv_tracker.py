"""100% Local & Offline Computer Vision Detection + Multi-Object Tracking (YOLO11 + ByteTrack)."""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import (
    APP_VERSION,
    BASE_DIR,
    FRAMES_MANIFEST_PATH,
    FUNCTIONAL_OBSERVATIONS_PATH,
    OUTPUT_DIR,
    WORK_FRAMES_DIR,
)
from src.functional_stage import render_functional_markdown
from src.schemas import (
    DetectedObject,
    FramesManifest,
    FunctionalObservationRecord,
    FunctionalReportOutput,
    TrackPoint,
    TrackSummary,
    TrackedTargetMatch,
)

MODELS_DIR = BASE_DIR / "models"
DEFAULT_YOLO_MODEL = MODELS_DIR / "yolo11n-obb.pt"
STREET_YOLO_MODEL = MODELS_DIR / "yolo11n.pt"

# COCO class ID -> (pipeline category, readable label)
COCO_CLASS_MAP: dict[int, tuple[str, str]] = {
    0: ("pedestrian", "pedestrian"),
    1: ("vehicle", "bicycle"),
    2: ("vehicle", "car"),
    3: ("vehicle", "motorcycle"),
    5: ("vehicle", "bus"),
    7: ("vehicle", "truck"),
    9: ("traffic_signal", "traffic_light"),
}
TRACKED_CLASS_IDS = sorted(COCO_CLASS_MAP.keys())

# DOTAv1 aerial OBB class names -> (pipeline category, readable label)
DOTA_NAME_MAP: dict[str, tuple[str, str]] = {
    "small vehicle": ("vehicle", "car"),
    "large vehicle": ("vehicle", "bus/truck"),
}


def _configure_offline_ultralytics() -> None:
    """Disable Ultralytics cloud sync / telemetry so tracking stays strictly local."""
    os.environ.setdefault("YOLO_VERBOSE", "false")
    try:
        from ultralytics import settings

        settings.update({"sync": False})
    except Exception:
        pass


def classify_maneuver(points: list[tuple[float, float]]) -> str:
    """Classify vehicle maneuver geometrically from normalized (0..1000) center trajectory.

    In image coordinates (+X right, +Y down):
      - Positive cross-product angle (+22°..+155°) = clockwise / right turn
      - Negative cross-product angle (-155°..-22°) = counter-clockwise / left turn
    """
    if len(points) < 2:
        return "unknown"

    x0, y0 = points[0]
    xn, yn = points[-1]
    net_disp = math.hypot(xn - x0, yn - y0)
    if net_disp < 16.0:
        return "stopped"

    if len(points) < 3:
        return "straight"

    mid = len(points) // 2
    xm, ym = points[mid]
    v1x, v1y = xm - x0, ym - y0
    v2x, v2y = xn - xm, yn - ym
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 8.0 or n2 < 8.0:
        return "straight"

    cross = v1x * v2y - v1y * v2x
    dot = v1x * v2x + v1y * v2y
    angle_deg = math.degrees(math.atan2(cross, dot))

    if 22.0 <= angle_deg <= 155.0:
        return "turning_right"
    if -155.0 <= angle_deg <= -22.0:
        return "turning_left"
    return "straight"


def _dominant_color_name(rgb_patch) -> str:
    """Estimate coarse vehicle color from the center crop of a BGR/RGB numpy array."""
    try:
        import numpy as np

        if rgb_patch is None or rgb_patch.size == 0:
            return ""
        h, w = rgb_patch.shape[:2]
        cy1, cy2 = max(0, int(h * 0.25)), max(1, int(h * 0.75))
        cx1, cx2 = max(0, int(w * 0.25)), max(1, int(w * 0.75))
        crop = rgb_patch[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return ""
        # OpenCV frames are BGR
        b, g, r = [float(x) for x in crop.reshape(-1, 3).mean(axis=0)]
        mx, mn = max(r, g, b), min(r, g, b)
        sat = (mx - mn) / mx if mx > 1 else 0.0
        if mx < 65:
            return "black"
        if mx > 185 and sat < 0.22:
            return "white"
        if sat < 0.18:
            return "gray"
        if r > g * 1.25 and r > b * 1.25:
            return "red"
        if b > r * 1.2 and b > g * 1.1:
            return "blue"
        if r > 150 and g > 130 and b < 110:
            return "yellow"
        if g > r * 1.15 and g > b * 1.15:
            return "green"
        return "silver" if mx > 130 else "dark"
    except Exception:
        return ""


def _matches_track_criteria(
    *,
    category: str,
    label: str,
    color: str,
    maneuver: str,
    criteria: str,
) -> bool:
    c = criteria.strip().lower()
    if not c:
        return category == "vehicle" and maneuver != "stopped"
    if "right" in c and maneuver == "turning_right":
        return category == "vehicle"
    if "left" in c and maneuver == "turning_left":
        return category == "vehicle"
    if "stopped" in c and maneuver == "stopped":
        return category == "vehicle"
    if "bus" in c and label == "bus":
        return True
    if "truck" in c and label == "truck":
        return True
    if "motorcycle" in c and label == "motorcycle":
        return True
    if "pedestrian" in c and category == "pedestrian":
        return True
    if color and color in c and category == "vehicle":
        return True
    return False


def _extract_detections_from_result(result, frame_bgr=None) -> list[dict[str, Any]]:
    """Convert one Ultralytics tracking result (OBB aerial or standard COCO) into 0..1000 dicts."""
    container = result.obb if getattr(result, "obb", None) is not None else result.boxes
    if container is None or len(container) == 0:
        return []

    is_obb = getattr(result, "obb", None) is not None
    names = getattr(result, "names", {}) or {}

    h, w = result.orig_shape[:2]
    if h <= 0 or w <= 0:
        return []

    xyxy_list = container.xyxy.cpu().tolist()
    cls_list = container.cls.cpu().tolist()
    conf_list = container.conf.cpu().tolist()
    id_list = container.id.cpu().tolist() if container.id is not None else [None] * len(xyxy_list)

    dets: list[dict[str, Any]] = []
    for xyxy, cls_id, conf, raw_id in zip(xyxy_list, cls_list, conf_list, id_list):
        cid = int(cls_id)
        if is_obb:
            cname = str(names.get(cid, "")).strip().lower()
            if cname not in DOTA_NAME_MAP:
                continue
            category, label = DOTA_NAME_MAP[cname]
        else:
            if cid not in COCO_CLASS_MAP:
                continue
            category, label = COCO_CLASS_MAP[cid]

        x1, y1, x2, y2 = xyxy
        nx1 = max(0, min(1000, int(round((x1 / w) * 1000.0))))
        ny1 = max(0, min(1000, int(round((y1 / h) * 1000.0))))
        nx2 = max(0, min(1000, int(round((x2 / w) * 1000.0))))
        ny2 = max(0, min(1000, int(round((y2 / h) * 1000.0))))
        if nx2 <= nx1 or ny2 <= ny1:
            continue

        color = ""
        if frame_bgr is not None and category == "vehicle":
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(w, int(x2)), min(h, int(y2))
            if ix2 > ix1 and iy2 > iy1:
                color = _dominant_color_name(frame_bgr[iy1:iy2, ix1:ix2])

        dets.append(
            {
                "raw_id": int(raw_id) if raw_id is not None else None,
                "category": category,
                "label": label,
                "color": color,
                "conf": round(float(conf), 3),
                "bbox_1000": [nx1, ny1, nx2, ny2],
                "center": ((nx1 + nx2) / 2.0, (ny1 + ny2) / 2.0),
            }
        )
    return dets


def run_cv_tracking_stage(
    *,
    frames_dir: Path = WORK_FRAMES_DIR,
    manifest_path: Path = FRAMES_MANIFEST_PATH,
    observations_path: Path = FUNCTIONAL_OBSERVATIONS_PATH,
    output_dir: Path = OUTPUT_DIR,
    output_name: str = "cv_tracking_report",
    video_path: Path | None = None,
    track_criteria: str = "vehicle turning right",
    model_path: Path = DEFAULT_YOLO_MODEL,
    imgsz: int = 960,
    conf: float = 0.16,
) -> tuple[list[FunctionalObservationRecord], FunctionalReportOutput, Path, Path]:
    """Run local YOLO11 + ByteTrack tracking, map results to 1fps manifest frames, and save validated JSON/MD."""
    _configure_offline_ultralytics()
    from ultralytics import YOLO

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}")

    manifest = FramesManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if not manifest.frames:
        raise ValueError("Manifest contains 0 frames.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    yolo_weights = str(model_path if model_path.is_file() else model_path)
    model = YOLO(yolo_weights)
    is_obb_model = getattr(model, "task", "") == "obb" or "obb" in Path(yolo_weights).name.lower()
    class_filter = None if is_obb_model else TRACKED_CLASS_IDS
    model_tag = f"{Path(yolo_weights).stem}+bytetrack (local)"

    t_start = time.perf_counter()

    # Resolve source video if available for high-fps ByteTrack continuity
    src_video = video_path
    if src_video is None and manifest.source_type == "video":
        cand = Path(manifest.source)
        if cand.is_file():
            src_video = cand

    # Map each 1fps manifest frame_id -> list of raw detections
    per_frame_dets: dict[str, list[dict[str, Any]]] = {f.frame_id: [] for f in manifest.frames}
    track_full_history: dict[int, list[tuple[float, float]]] = defaultdict(list)
    track_meta: dict[int, dict[str, str]] = {}

    if src_video is not None and src_video.is_file():
        import cv2

        cap = cv2.VideoCapture(str(src_video))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        manifest_fps = float(manifest.fps or (1.0 / manifest.interval_sec if manifest.interval_sec else 1.0))
        # Track at >= max(manifest_fps * 2, 8.0) fps so ByteTrack stays locked smoothly at 4fps+
        desired_track_fps = min(video_fps, max(8.0, manifest_fps * 2.0))
        stride = max(1, int(round(video_fps / desired_track_fps)))
        target_timestamps = [
            (f.frame_id, float(f.timestamp_sec if f.timestamp_sec is not None else i / manifest_fps))
            for i, f in enumerate(manifest.frames)
        ]
        max_ts = max(ts for _, ts in target_timestamps) + (1.0 / max(1.0, manifest_fps)) + 0.5
        best_frame_delta: dict[str, float] = {fid: 9999.0 for fid, _ in target_timestamps}

        frame_idx = 0
        print(
            f"[cv-track] Running local YOLO11+ByteTrack on {src_video.name} "
            f"(video_fps={video_fps:.1f}, target_fps={manifest_fps:.1f}, stride={stride}, imgsz={imgsz})...",
            flush=True,
        )
        while cap.isOpened():
            ok, frame_bgr = cap.read()
            if not ok:
                break
            cur_ts = frame_idx / video_fps
            if cur_ts > max_ts:
                break
            if frame_idx % stride == 0:
                results = model.track(
                    frame_bgr,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=class_filter,
                    imgsz=imgsz,
                    conf=conf,
                    verbose=False,
                )
                dets = _extract_detections_from_result(results[0], frame_bgr)
                for d in dets:
                    if d["raw_id"] is not None:
                        rid = d["raw_id"]
                        track_full_history[rid].append(d["center"])
                        if rid not in track_meta:
                            track_meta[rid] = {
                                "category": d["category"],
                                "label": d["label"],
                                "color": d["color"],
                            }
                        elif not track_meta[rid]["color"] and d["color"]:
                            track_meta[rid]["color"] = d["color"]

                # Assign detections to the closest 1fps manifest frame
                for fid, tgt_ts in target_timestamps:
                    delta = abs(cur_ts - tgt_ts)
                    if delta < best_frame_delta[fid]:
                        best_frame_delta[fid] = delta
                        per_frame_dets[fid] = dets
            frame_idx += 1
        cap.release()
    else:
        import cv2

        print(f"[cv-track] Running local YOLO11+ByteTrack over {len(manifest.frames)} frame images...", flush=True)
        for f in manifest.frames:
            img_path = frames_dir / f.file
            frame_bgr = cv2.imread(str(img_path))
            results = model.track(
                frame_bgr,
                persist=True,
                tracker="bytetrack.yaml",
                classes=class_filter,
                imgsz=imgsz,
                conf=conf,
                verbose=False,
            )
            dets = _extract_detections_from_result(results[0], frame_bgr)
            for d in dets:
                if d["raw_id"] is not None:
                    rid = d["raw_id"]
                    track_full_history[rid].append(d["center"])
                    if rid not in track_meta:
                        track_meta[rid] = {
                            "category": d["category"],
                            "label": d["label"],
                            "color": d["color"],
                        }
            per_frame_dets[f.frame_id] = dets

    # Compute deterministic geometric maneuver for every persistent ByteTrack ID
    track_maneuver: dict[int, str] = {}
    for rid, pts in track_full_history.items():
        track_maneuver[rid] = classify_maneuver(pts)

    # Identify tracks that appear across >= 2 sampled 1fps frames
    sampled_presence: dict[int, list[str]] = defaultdict(list)
    for f in manifest.frames:
        seen_in_frame: set[int] = set()
        for d in per_frame_dets[f.frame_id]:
            if d["raw_id"] is not None and d["raw_id"] not in seen_in_frame:
                sampled_presence[d["raw_id"]].append(f.frame_id)
                seen_in_frame.add(d["raw_id"])

    # Assign clean sequential TRK-1, TRK-2, ... IDs sorted by persistence
    persistent_rids = sorted(
        [rid for rid, fids in sampled_presence.items() if len(fids) >= 2],
        key=lambda rid: (-len(sampled_presence[rid]), rid),
    )
    rid_to_trk: dict[int, str] = {rid: f"TRK-{i}" for i, rid in enumerate(persistent_rids, start=1)}

    # Decide which persistent tracks are primary highlighted targets
    matched_rids = [
        rid
        for rid in persistent_rids
        if _matches_track_criteria(
            category=track_meta[rid]["category"],
            label=track_meta[rid]["label"],
            color=track_meta[rid]["color"],
            maneuver=track_maneuver[rid],
            criteria=track_criteria,
        )
    ]

    criteria_matched_strict = len(matched_rids) > 0
    if not matched_rids:
        # Highlight top 5 longest-tracked moving vehicles so trajectory visualization is always informative
        moving = [
            rid
            for rid in persistent_rids
            if track_meta[rid]["category"] == "vehicle" and track_maneuver[rid] != "stopped"
        ]
        matched_rids = (moving or persistent_rids)[:5]
    else:
        matched_rids = matched_rids[:8]

    target_rids = set(matched_rids)
    elapsed_total = round(time.perf_counter() - t_start, 2)
    per_frame_elapsed = round(elapsed_total / max(1, len(manifest.frames)), 2)

    # Build FunctionalObservationRecord per 1fps frame and write functional_observations.jsonl
    records: list[FunctionalObservationRecord] = []
    seen_targets_so_far: set[int] = set()
    observations_path.parent.mkdir(parents=True, exist_ok=True)
    if observations_path.exists():
        observations_path.unlink()

    for f in manifest.frames:
        dets = per_frame_dets[f.frame_id]
        detected_objs: list[DetectedObject] = []
        tracked_targets: list[TrackedTargetMatch] = []
        veh_count = 0
        ped_count = 0

        for d in dets:
            rid = d["raw_id"]
            trk_id = rid_to_trk.get(rid) if rid is not None else None
            maneuver = track_maneuver.get(rid, "unknown") if rid is not None else "unknown"
            is_tgt = rid in target_rids if rid is not None else False

            if d["category"] == "vehicle":
                veh_count += 1
            elif d["category"] == "pedestrian":
                ped_count += 1

            detected_objs.append(
                DetectedObject(
                    label=d["label"],
                    category=d["category"],
                    color=d["color"],
                    maneuver=maneuver,
                    bbox_1000=d["bbox_1000"],
                    track_id=trk_id,
                    is_target=is_tgt,
                )
            )

            if is_tgt and trk_id is not None:
                status = "newly_matched" if rid not in seen_targets_so_far else "continuing"
                seen_targets_so_far.add(rid)
                desc = f"{d['color']} {d['label']}".strip()
                reason = (
                    track_criteria
                    if criteria_matched_strict
                    else f"active tracked {d['label']} ({maneuver})"
                )
                tracked_targets.append(
                    TrackedTargetMatch(
                        track_id=trk_id,
                        description=desc,
                        matched_criteria=reason,
                        status=status,
                        maneuver=maneuver,
                        bbox_1000=d["bbox_1000"],
                    )
                )

        maneuver_counts = defaultdict(int)
        for obj in detected_objs:
            if obj.category == "vehicle" and obj.maneuver != "unknown":
                maneuver_counts[obj.maneuver] += 1
        maneuver_note = ", ".join(f"{k}={v}" for k, v in sorted(maneuver_counts.items()))
        summary = (
            f"YOLO11+ByteTrack detected {veh_count} vehicles and {ped_count} pedestrians "
            f"({len(tracked_targets)} active target tracks"
            + (f"; maneuvers: {maneuver_note}" if maneuver_note else "")
            + ")."
        )

        rec = FunctionalObservationRecord(
            item_key=f"cv:{f.frame_id}:{f.sha256[:8]}",
            frame_id=f.frame_id,
            file=f.file,
            timestamp_sec=f.timestamp_sec,
            preset="urban_traffic",
            track_criteria=track_criteria,
            custom_prompt="Local offline YOLO11 + ByteTrack vehicle/pedestrian detection & tracking",
            model=model_tag,
            elapsed_sec=per_frame_elapsed,
            created_at=datetime.now(timezone.utc).isoformat(),
            vehicle_count=veh_count,
            pedestrian_count=ped_count,
            detected_objects=detected_objs,
            traffic_violations=[],
            tracked_targets=tracked_targets,
            custom_findings=[
                f"Persistent tracks in frame: {sum(1 for o in detected_objs if o.track_id)}",
            ],
            frame_summary=summary,
            uncertainties=[],
        )
        records.append(rec)
        with observations_path.open("a", encoding="utf-8") as fh:
            fh.write(rec.model_dump_json() + "\n")

    # Build deterministic FunctionalReportOutput (zero LLM delay or hallucination!)
    veh_counts = [r.vehicle_count for r in records]
    ped_counts = [r.pedestrian_count for r in records]
    avg_veh = round(sum(veh_counts) / len(records), 2)
    peak_veh = max(veh_counts)
    avg_ped = round(sum(ped_counts) / len(records), 2)
    peak_ped = max(ped_counts)

    track_map: dict[str, dict[str, Any]] = {}
    per_frame_metrics: list[dict[str, Any]] = []
    for r in records:
        per_frame_metrics.append(
            {
                "frame_id": r.frame_id,
                "file": r.file,
                "timestamp_sec": r.timestamp_sec,
                "vehicle_count": r.vehicle_count,
                "pedestrian_count": r.pedestrian_count,
                "violation_count": 0,
                "tracked_count": len(r.tracked_targets),
                "frame_summary": r.frame_summary,
                "custom_findings": r.custom_findings,
            }
        )
        for trk in r.tracked_targets:
            entry = track_map.setdefault(
                trk.track_id,
                {
                    "track_id": trk.track_id,
                    "description": trk.description,
                    "matched_criteria": trk.matched_criteria,
                    "points": [],
                },
            )
            entry["points"].append(
                TrackPoint(
                    frame_id=r.frame_id,
                    timestamp_sec=r.timestamp_sec,
                    status=trk.status,
                    maneuver=trk.maneuver,
                    bbox_1000=trk.bbox_1000,
                )
            )

    tracks: list[TrackSummary] = []
    for tid, data in sorted(track_map.items(), key=lambda kv: int(kv[0].split("-")[1])):
        pts = data["points"]
        tracks.append(
            TrackSummary(
                track_id=tid,
                description=data["description"],
                matched_criteria=data["matched_criteria"],
                first_frame_id=pts[0].frame_id,
                last_frame_id=pts[-1].frame_id,
                frame_count=len(pts),
                trajectory=pts,
            )
        )

    right_turn_count = sum(1 for rid in persistent_rids if track_maneuver[rid] == "turning_right")
    left_turn_count = sum(1 for rid in persistent_rids if track_maneuver[rid] == "turning_left")
    straight_count = sum(1 for rid in persistent_rids if track_maneuver[rid] == "straight")
    stopped_count = sum(1 for rid in persistent_rids if track_maneuver[rid] == "stopped")

    manifest_fps_label = manifest.fps or (round(1.0 / manifest.interval_sec, 2) if manifest.interval_sec else 1.0)
    exec_summary = (
        f"Local offline YOLO11 + ByteTrack processed {len(records)} frames at {manifest_fps_label} fps in {elapsed_total:.1f}s. "
        f"Detected an average of {avg_veh} vehicles/frame (peak {peak_veh}) and {avg_ped} pedestrians/frame (peak {peak_ped}), "
        f"tracking {len(persistent_rids)} persistent multi-frame objects "
        f"(turning_right={right_turn_count}, turning_left={left_turn_count}, straight={straight_count}, stopped={stopped_count})."
    )
    if not criteria_matched_strict and track_criteria:
        exec_summary += (
            f" No vehicle strictly matched '{track_criteria}' in this clip; "
            f"displaying top {len(tracks)} longest-tracked active vehicles instead."
        )

    report = FunctionalReportOutput(
        app_version=APP_VERSION,
        title="Local YOLO11 + ByteTrack Traffic & Tracking Report",
        executive_summary=exec_summary,
        key_findings=[
            f"Total persistent multi-frame tracks: {len(persistent_rids)} (highlighted targets: {len(tracks)})",
            f"Vehicle maneuvers: {right_turn_count} turning right, {left_turn_count} turning left, {straight_count} straight, {stopped_count} stopped",
            f"Peak vehicles observed simultaneously: {peak_veh} (avg {avg_veh}/frame)",
            f"Peak pedestrians observed simultaneously: {peak_ped} (avg {avg_ped}/frame)",
            f"Total CPU processing time: {elapsed_total:.1f}s (100% local & offline)",
        ],
        recommendations=[
            "Click any TRK-N badge below or in the Frame Studio to highlight its exact moving trajectory across frames.",
            "Combine with Story Reduce (qwen2.5vl:3b) for high-level scene narration and OCR captions.",
        ],
        speculations_and_limits=[
            "Top-down aerial angles with very small distant cars may miss tiny vehicles below ~12px.",
            "Traffic violations require lane/signal geometry calibration and are therefore left empty unless visually confirmed.",
        ],
        preset="urban_traffic",
        custom_prompt="Local offline YOLO11 + ByteTrack vehicle/pedestrian detection & tracking",
        track_criteria=track_criteria,
        language="en",
        model=model_tag,
        frame_count=len(records),
        avg_vehicle_count=avg_veh,
        peak_vehicle_count=peak_veh,
        avg_pedestrian_count=avg_ped,
        peak_pedestrian_count=peak_ped,
        total_violation_events=0,
        violations=[],
        tracks=tracks,
        per_frame_metrics=per_frame_metrics,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{output_name}.json"
    md_path = output_dir / f"{output_name}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_functional_markdown(report), encoding="utf-8")

    print(
        f"[cv-track] Done in {elapsed_total:.1f}s -> {len(persistent_rids)} persistent tracks, "
        f"peak_veh={peak_veh}, right_turns={right_turn_count}, saved {json_path}",
        flush=True,
    )
    return records, report, md_path, json_path
