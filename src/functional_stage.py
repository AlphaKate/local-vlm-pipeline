"""Functional Visual Analytics & Cross-Frame Object Tracking (Map-Reduce)."""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import (
    DEFAULT_MAP_MODEL,
    DEFAULT_REDUCE_MODEL,
    FRAMES_MANIFEST_PATH,
    FUNCTIONAL_OBSERVATIONS_PATH,
    OUTPUT_DIR,
    WORK_FRAMES_DIR,
)
from src.ollama_client import LocalOllamaClient
from src.schemas import (
    FramesManifest,
    FunctionalMapResponse,
    FunctionalObservationRecord,
    FunctionalReduceModelResponse,
    FunctionalReportOutput,
    TrackPoint,
    TrackSummary,
    TrackedTargetMatch,
)

FUNCTIONAL_PRESETS: dict[str, dict[str, str]] = {
    "urban_traffic": {
        "name": "Urban Traffic & Violation Monitor",
        "description": (
            "Monitor vehicle and pedestrian counts, flag directly visible traffic violations, "
            "label maneuvers (turning right/left, straight, stopped), and continuously track "
            "target vehicles across sequential frames."
        ),
        "instructions": (
            "Inspect this urban traffic scene carefully:\n"
            "1. Count all visible motor vehicles in the monitored area (vehicle_count) and visible pedestrians (pedestrian_count).\n"
            "2. List key visible objects in detected_objects with category ('vehicle', 'pedestrian', 'traffic_signal', 'other'), "
            "color, maneuver ('straight', 'turning_right', 'turning_left', 'stopped', 'crossing', 'unknown'), "
            "and normalized bounding box bbox_1000 as [x1, y1, x2, y2] in 0..1000 coordinates (top-left to bottom-right).\n"
            "3. Report traffic_violations ONLY when clearly supported by visual evidence (e.g., blocking marked crosswalk, "
            "entering on red signal, wrong-way lane, illegal turn). Never fabricate violations; if none are clearly visible, return [].\n"
            "4. Mark any vehicle/object matching the user's tracking criteria in tracked_targets AND continue tracking previously "
            "assigned track IDs (e.g., TRK-1) across frames with updated bbox_1000.\n"
            "5. Record any occlusions, low resolution, or ambiguities in uncertainties."
        ),
    },
    "custom_functional": {
        "name": "Custom Functional Analysis",
        "description": "Run any custom functional inspection task, KPI count, or object tracking rule.",
        "instructions": (
            "Perform a strictly factual functional visual inspection according to the user's custom request:\n"
            "1. Populate vehicle_count / pedestrian_count if relevant (otherwise 0).\n"
            "2. List key relevant objects in detected_objects with normalized bbox_1000 [x1, y1, x2, y2] in 0..1000 coordinates.\n"
            "3. Put concrete, grounded answers to the user's functional questions into custom_findings.\n"
            "4. If tracking criteria or previously tracked IDs are provided, update tracked_targets with persistent track_ids and bbox_1000.\n"
            "5. Never invent unseen details; list limitations or unclear regions in uncertainties."
        ),
    },
}

FUNCTIONAL_MAP_SYSTEM_PROMPT = """\
You are a disciplined local computer-vision analytics assistant operating strictly offline.
Rules:
1. Respond in English ONLY with valid JSON matching the schema.
2. Bounding boxes MUST use normalized integer coordinates [x1, y1, x2, y2] where 0 is top/left and 1000 is bottom/right.
3. Base all counts, detections, maneuvers, and violations STRICTLY on what is directly visible in this frame.
4. NEVER invent traffic violations or objects that are not visible; use [] when none apply.
5. Keep persistent track_id labels consistent with previously active tracks when the same object remains visible.
"""

FUNCTIONAL_REDUCE_SYSTEM_PROMPT = """\
You are an objective English visual analytics reporter synthesizing frame-by-frame structured metrics.
Rules:
1. Write clear, concise English grounded strictly in the provided per-frame metrics, violations, and tracks.
2. NEVER invent violations, counts, or track events not present in the input data.
3. Clearly note visual limitations (e.g., static 1-fps sampling, occlusion, or VLM estimation uncertainty) inside speculations_and_limits.
4. Return ONLY valid JSON matching the schema.
"""


def _bbox_center(bbox: list[int] | None) -> tuple[float, float] | None:
    if not bbox or len(bbox) != 4:
        return None
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _bbox_iou(a: list[int] | None, b: list[int] | None) -> float:
    if not a or not b:
        return 0.0
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _center_distance(a: list[int] | None, b: list[int] | None) -> float:
    ca = _bbox_center(a)
    cb = _bbox_center(b)
    if ca is None or cb is None:
        return 9999.0
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1])


def build_functional_item_key(
    frame_id: str,
    sha256: str,
    preset: str,
    track_criteria: str,
    custom_prompt: str,
) -> str:
    cfg_sig = hashlib.sha256(
        f"{preset}|{track_criteria.strip().lower()}|{custom_prompt.strip().lower()}".encode("utf-8")
    ).hexdigest()[:8]
    return f"func:{frame_id}:{sha256[:8]}:{cfg_sig}"


def load_functional_observations(path: Path) -> dict[str, FunctionalObservationRecord]:
    existing: dict[str, FunctionalObservationRecord] = {}
    if not path.is_file():
        return existing
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = FunctionalObservationRecord.model_validate_json(line)
            except Exception as exc:
                raise ValueError(f"Corrupted JSONL line {line_no} in {path}: {exc}") from exc
            existing[rec.item_key] = rec
    return existing


def _append_functional_observation(path: Path, rec: FunctionalObservationRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(rec.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())


def _reconcile_tracks(
    parsed: FunctionalMapResponse,
    active_tracks: dict[str, dict[str, Any]],
    next_track_num: int,
    track_criteria: str,
) -> tuple[list[TrackedTargetMatch], int]:
    """Maintain stable persistent TRK-N IDs across sequential frames using ID + spatial matching."""
    reconciled: list[TrackedTargetMatch] = []
    used_ids: set[str] = set()

    # Also auto-promote any detected_object marked is_target or matching maneuver if tracked_targets was empty
    candidates = list(parsed.tracked_targets)
    if not candidates and track_criteria.strip():
        crit_low = track_criteria.strip().lower()
        for obj in parsed.detected_objects:
            maneuver_match = (
                ("right" in crit_low and "right" in obj.maneuver.lower())
                or ("left" in crit_low and "left" in obj.maneuver.lower())
                or (obj.color and obj.color.lower() in crit_low and obj.category == "vehicle")
            )
            if obj.is_target or maneuver_match:
                candidates.append(
                    TrackedTargetMatch(
                        track_id=obj.track_id or "",
                        description=f"{obj.color} {obj.label}".strip(),
                        matched_criteria=track_criteria,
                        status="newly_matched",
                        maneuver=obj.maneuver,
                        bbox_1000=obj.bbox_1000,
                    )
                )

    for target in candidates:
        chosen_id = target.track_id.strip().upper() if target.track_id else ""
        if chosen_id in active_tracks and chosen_id not in used_ids:
            status = "continuing" if target.status != "exited" else "exited"
        else:
            # Try spatial matching against active tracks (1fps vehicle motion <= ~220 norm units)
            best_id: str | None = None
            best_score = -1.0
            for tid, info in active_tracks.items():
                if tid in used_ids:
                    continue
                iou = _bbox_iou(target.bbox_1000, info.get("last_bbox"))
                dist = _center_distance(target.bbox_1000, info.get("last_bbox"))
                desc_overlap = (
                    0.25
                    if info.get("description", "").lower() in target.description.lower()
                    or target.description.lower() in info.get("description", "").lower()
                    else 0.0
                )
                if iou > 0.15 or dist < 220.0:
                    score = iou + max(0.0, (220.0 - dist) / 220.0) * 0.5 + desc_overlap
                    if score > best_score:
                        best_score = score
                        best_id = tid

            if best_id is not None:
                chosen_id = best_id
                status = "continuing" if target.status != "exited" else "exited"
            else:
                if not chosen_id or not chosen_id.startswith("TRK-") or chosen_id in used_ids:
                    chosen_id = f"TRK-{next_track_num}"
                    next_track_num += 1
                status = "newly_matched"

        used_ids.add(chosen_id)
        updated = TrackedTargetMatch(
            track_id=chosen_id,
            description=target.description,
            matched_criteria=target.matched_criteria or track_criteria or "pinned_target",
            status=status,
            maneuver=target.maneuver,
            bbox_1000=target.bbox_1000,
        )
        reconciled.append(updated)

        if status != "exited":
            active_tracks[chosen_id] = {
                "track_id": chosen_id,
                "description": updated.description,
                "matched_criteria": updated.matched_criteria,
                "last_bbox": updated.bbox_1000,
                "maneuver": updated.maneuver,
            }

        # Sync track_id & is_target back onto matching detected_objects for unified GUI overlay
        for obj in parsed.detected_objects:
            if obj.bbox_1000 and updated.bbox_1000:
                if _bbox_iou(obj.bbox_1000, updated.bbox_1000) >= 0.35 or _center_distance(
                    obj.bbox_1000, updated.bbox_1000
                ) < 60.0:
                    obj.track_id = chosen_id
                    obj.is_target = True

    return reconciled, next_track_num


def run_functional_map_stage(
    *,
    client: LocalOllamaClient,
    model: str = DEFAULT_MAP_MODEL,
    frames_dir: Path = WORK_FRAMES_DIR,
    manifest_path: Path = FRAMES_MANIFEST_PATH,
    observations_path: Path = FUNCTIONAL_OBSERVATIONS_PATH,
    preset: str = "urban_traffic",
    custom_prompt: str = "",
    track_criteria: str = "",
    manual_seeds: list[dict[str, Any]] | None = None,
    reset: bool = False,
    progress_cb=None,
) -> list[FunctionalObservationRecord]:
    """Run per-frame functional visual analytics with cross-frame persistent target tracking."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frames manifest not found at {manifest_path}. Run the 'prepare' stage first."
        )

    manifest = FramesManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if not manifest.frames:
        raise ValueError("Frames manifest contains 0 frames.")

    if preset not in FUNCTIONAL_PRESETS:
        preset = "custom_functional"

    if reset and observations_path.exists():
        observations_path.unlink()

    client.ensure_model_available(model)

    existing = load_functional_observations(observations_path)
    active_tracks: dict[str, dict[str, Any]] = {}
    next_track_num = 1

    # Seed any manually marked target boxes from the GUI (e.g. user drew a box on Frame 1)
    for seed in manual_seeds or []:
        tid = str(seed.get("track_id") or f"TRK-{next_track_num}").upper()
        next_track_num += 1
        active_tracks[tid] = {
            "track_id": tid,
            "description": str(seed.get("description") or "User-selected target vehicle"),
            "matched_criteria": str(seed.get("matched_criteria") or track_criteria or "user_marked_box"),
            "last_bbox": seed.get("bbox_1000"),
            "maneuver": "unknown",
        }

    ordered_records: list[FunctionalObservationRecord] = []
    total = len(manifest.frames)
    preset_info = FUNCTIONAL_PRESETS[preset]

    for idx, frame in enumerate(manifest.frames, start=1):
        key = build_functional_item_key(
            frame.frame_id, frame.sha256, preset, track_criteria, custom_prompt
        )
        if key in existing:
            rec = existing[key]
            ordered_records.append(rec)
            # Rebuild active_tracks state from resumed records so continuity is preserved!
            for trk in rec.tracked_targets:
                if trk.status != "exited":
                    active_tracks[trk.track_id] = {
                        "track_id": trk.track_id,
                        "description": trk.description,
                        "matched_criteria": trk.matched_criteria,
                        "last_bbox": trk.bbox_1000,
                        "maneuver": trk.maneuver,
                    }
                    if trk.track_id.startswith("TRK-"):
                        try:
                            next_track_num = max(next_track_num, int(trk.track_id.split("-")[1]) + 1)
                        except ValueError:
                            pass
            msg = f"[functional-map] ({idx}/{total}) Skipping already processed {frame.frame_id}"
            print(msg, flush=True)
            if progress_cb:
                progress_cb(idx, total, msg)
            continue

        img_path = frames_dir / frame.file
        if not img_path.is_file():
            raise FileNotFoundError(f"Frame file missing: {img_path}")

        ts_label = f" (timestamp {frame.timestamp_sec:.2f}s)" if frame.timestamp_sec is not None else ""
        prompt_parts = [
            f"Frame {frame.frame_id}{ts_label} (sequential 1fps frame {idx} of {total}).",
            f"Preset: {preset_info['name']}",
            preset_info["instructions"],
        ]
        if custom_prompt.strip():
            prompt_parts.append(f"User functional request: {custom_prompt.strip()}")
        if track_criteria.strip():
            prompt_parts.append(
                f"Target vehicle/object tracking criteria: '{track_criteria.strip()}'. "
                "If a visible object matches this criteria, include it in tracked_targets with bbox_1000."
            )
        if active_tracks:
            compact_tracks = [
                f"{t['track_id']}: {t['description']} bbox={t['last_bbox']} ({t.get('maneuver', 'unknown')})"
                for t in list(active_tracks.values())[:5]
            ]
            prompt_parts.append(
                "Previously marked targets — CONTINUE tracking them with the SAME track_id and updated bbox_1000 "
                "(or status='exited' if gone):\n" + "\n".join(compact_tracks)
            )

        msg = f"[functional-map] ({idx}/{total}) Inspecting frame {frame.frame_id} with {model}..."
        print(msg, flush=True)
        if progress_cb:
            progress_cb(idx - 1, total, msg)

        parsed, elapsed = client.chat_structured(
            model=model,
            system_prompt=FUNCTIONAL_MAP_SYSTEM_PROMPT,
            user_prompt="\n\n".join(prompt_parts),
            response_model=FunctionalMapResponse,
            image_paths=[img_path],
            temperature=0.1,
            num_predict=2048,
        )

        reconciled_tracks, next_track_num = _reconcile_tracks(
            parsed, active_tracks, next_track_num, track_criteria
        )
        parsed.tracked_targets = reconciled_tracks

        record = FunctionalObservationRecord(
            item_key=key,
            frame_id=frame.frame_id,
            file=frame.file,
            timestamp_sec=frame.timestamp_sec,
            preset=preset,
            track_criteria=track_criteria,
            custom_prompt=custom_prompt,
            model=model,
            elapsed_sec=elapsed,
            created_at=datetime.now(timezone.utc).isoformat(),
            **parsed.model_dump(),
        )
        _append_functional_observation(observations_path, record)
        existing[key] = record
        ordered_records.append(record)

        done_msg = (
            f"[functional-map] ({idx}/{total}) Done in {elapsed:.1f}s -> "
            f"vehicles={record.vehicle_count}, pedestrians={record.pedestrian_count}, "
            f"violations={len(record.traffic_violations)}, tracked={len(record.tracked_targets)}"
        )
        print(done_msg, flush=True)
        if progress_cb:
            progress_cb(idx, total, done_msg)

    return ordered_records


def render_functional_markdown(report: FunctionalReportOutput) -> str:
    """Render a FunctionalReportOutput into a structured English Markdown report."""
    lines = [
        f"# {report.title}",
        "",
        f"- **App Version:** `v{report.app_version}`",
        f"- **Analysis Type:** `functional` (`{report.preset}`)",
        f"- **Model:** `{report.model}`",
        f"- **Frames Analyzed:** `{report.frame_count}`",
        f"- **Tracking Criteria:** `{report.track_criteria or 'None'}`",
        f"- **Generated (UTC):** `{report.created_at}`",
        "",
        "## Key Metrics Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Average Vehicles / Frame | **{report.avg_vehicle_count}** |",
        f"| Peak Vehicles in Area | **{report.peak_vehicle_count}** |",
        f"| Average Pedestrians / Frame | **{report.avg_pedestrian_count}** |",
        f"| Peak Pedestrians in Area | **{report.peak_pedestrian_count}** |",
        f"| Observed Traffic Violation Events | **{report.total_violation_events}** |",
        f"| Tracked Target Objects | **{len(report.tracks)}** |",
        "",
        "## Executive Summary",
        "",
        report.executive_summary.strip(),
        "",
    ]

    if report.key_findings:
        lines.extend(["## Key Findings", ""])
        for item in report.key_findings:
            lines.append(f"- {item}")
        lines.append("")

    if report.violations:
        lines.extend(["## Observed Traffic Violations", ""])
        for v in report.violations:
            lines.append(
                f"- **Frame `{v['frame_id']}`** ({v.get('timestamp_sec')}s) — "
                f"`{v['violation_type']}` ({v['confidence']} confidence): "
                f"{v['vehicle_description']} — {v['evidence']}"
            )
        lines.append("")

    if report.tracks:
        lines.extend(["## Persistent Target Tracks", ""])
        for trk in report.tracks:
            lines.append(
                f"- **`{trk.track_id}`** ({trk.description}) — matched `{trk.matched_criteria}` "
                f"across frames `{trk.first_frame_id}` to `{trk.last_frame_id}` ({trk.frame_count} frames)"
            )
        lines.append("")

    if report.recommendations:
        lines.extend(["## Recommendations", ""])
        for rec in report.recommendations:
            lines.append(f"- {rec}")
        lines.append("")

    lines.extend(["## Speculations & Visual Limitations", ""])
    if report.speculations_and_limits:
        for lim in report.speculations_and_limits:
            lines.append(f"- {lim}")
    else:
        lines.append("- Counts and bounding boxes are local VLM visual estimates.")
    lines.append("")
    return "\n".join(lines)


def run_functional_reduce_stage(
    *,
    client: LocalOllamaClient,
    model: str = DEFAULT_REDUCE_MODEL,
    observations_path: Path = FUNCTIONAL_OBSERVATIONS_PATH,
    output_dir: Path = OUTPUT_DIR,
    output_name: str = "functional_report",
    temperature: float = 0.2,
) -> tuple[FunctionalReportOutput, Path, Path]:
    """Aggregate deterministic KPI metrics + tracks and synthesize English report + validated JSON."""
    existing = load_functional_observations(observations_path)
    if not existing:
        raise FileNotFoundError(
            f"No functional observations found in {observations_path}. Run functional Map first."
        )

    records = sorted(existing.values(), key=lambda r: r.frame_id)
    frame_count = len(records)

    veh_counts = [r.vehicle_count for r in records]
    ped_counts = [r.pedestrian_count for r in records]
    avg_veh = round(sum(veh_counts) / frame_count, 2)
    peak_veh = max(veh_counts)
    avg_ped = round(sum(ped_counts) / frame_count, 2)
    peak_ped = max(ped_counts)

    violations_flat: list[dict[str, Any]] = []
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
                "violation_count": len(r.traffic_violations),
                "tracked_count": len(r.tracked_targets),
                "frame_summary": r.frame_summary,
                "custom_findings": r.custom_findings,
            }
        )
        for v in r.traffic_violations:
            violations_flat.append(
                {
                    "frame_id": r.frame_id,
                    "timestamp_sec": r.timestamp_sec,
                    **v.model_dump(),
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
    for tid, data in sorted(track_map.items()):
        pts: list[TrackPoint] = data["points"]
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

    client.ensure_model_available(model)

    compact_summary_input = {
        "preset": records[0].preset,
        "custom_prompt": records[0].custom_prompt,
        "track_criteria": records[0].track_criteria,
        "frame_count": frame_count,
        "avg_vehicle_count": avg_veh,
        "peak_vehicle_count": peak_veh,
        "avg_pedestrian_count": avg_ped,
        "peak_pedestrian_count": peak_ped,
        "total_violation_events": len(violations_flat),
        "violations": violations_flat,
        "tracks": [t.model_dump() for t in tracks],
        "per_frame_metrics": per_frame_metrics,
    }

    print(
        f"[functional-reduce] Synthesizing report over {frame_count} frames with {model}...",
        flush=True,
    )
    parsed, elapsed = client.chat_structured(
        model=model,
        system_prompt=FUNCTIONAL_REDUCE_SYSTEM_PROMPT,
        user_prompt=(
            "Synthesize an executive English functional report strictly grounded in these aggregated metrics:\n"
            + json.dumps(compact_summary_input, indent=2, ensure_ascii=False)
        ),
        response_model=FunctionalReduceModelResponse,
        image_paths=None,
        temperature=temperature,
        num_predict=2048,
    )

    report = FunctionalReportOutput(
        preset=records[0].preset,
        custom_prompt=records[0].custom_prompt,
        track_criteria=records[0].track_criteria,
        language="en",
        model=model,
        frame_count=frame_count,
        avg_vehicle_count=avg_veh,
        peak_vehicle_count=peak_veh,
        avg_pedestrian_count=avg_ped,
        peak_pedestrian_count=peak_ped,
        total_violation_events=len(violations_flat),
        violations=violations_flat,
        tracks=tracks,
        per_frame_metrics=per_frame_metrics,
        created_at=datetime.now(timezone.utc).isoformat(),
        **parsed.model_dump(),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{output_name}.json"
    md_path = output_dir / f"{output_name}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_functional_markdown(report), encoding="utf-8")

    print(f"[functional-reduce] Done in {elapsed:.1f}s -> {md_path} & {json_path}", flush=True)
    return report, md_path, json_path
