# Local YOLO11 + ByteTrack Traffic & Tracking Report

- **App Version:** `v1.9.0`
- **Analysis Type:** `functional` (`urban_traffic`)
- **Model:** `yolo11n-obb+bytetrack (local)`
- **Frames Analyzed:** `68`
- **Tracking Criteria:** `vehicle turning right`
- **Generated (UTC):** `2026-12-22T10:12:37.262236+00:00`

## Key Metrics Summary

| Metric | Value |
|---|---|
| Average Vehicles / Frame | **9.71** |
| Peak Vehicles in Area | **20** |
| Average Pedestrians / Frame | **0.0** |
| Peak Pedestrians in Area | **0** |
| Observed Traffic Violation Events | **0** |
| Tracked Target Objects | **5** |

## Executive Summary

Local offline YOLO11 + ByteTrack processed 68 frames at 4.0 fps in 11.3s. Detected an average of 9.71 vehicles/frame (peak 20) and 0.0 pedestrians/frame (peak 0), tracking 44 persistent multi-frame objects (turning_right=5, turning_left=1, straight=26, stopped=12).

## Key Findings

- Total persistent multi-frame tracks: 44 (highlighted targets: 5)
- Vehicle maneuvers: 5 turning right, 1 turning left, 26 straight, 12 stopped
- Peak vehicles observed simultaneously: 20 (avg 9.71/frame)
- Peak pedestrians observed simultaneously: 0 (avg 0.0/frame)
- Total CPU processing time: 11.3s (100% local & offline)

## Persistent Target Tracks

- **`TRK-6`** (gray car) — matched `vehicle turning right` across frames `0035` to `0061` (27 frames)
- **`TRK-7`** (gray car) — matched `vehicle turning right` across frames `0036` to `0065` (24 frames)
- **`TRK-8`** (gray car) — matched `vehicle turning right` across frames `0028` to `0051` (23 frames)
- **`TRK-27`** (blue car) — matched `vehicle turning right` across frames `0001` to `0011` (10 frames)
- **`TRK-37`** (gray car) — matched `vehicle turning right` across frames `0001` to `0006` (4 frames)

## Recommendations

- Click any TRK-N badge below or in the Frame Studio to highlight its exact moving trajectory across frames.
- Combine with Story Reduce (qwen2.5vl:3b) for high-level scene narration and OCR captions.

## Speculations & Visual Limitations

- Top-down aerial angles with very small distant cars may miss tiny vehicles below ~12px.
- Traffic violations require lane/signal geometry calibration and are therefore left empty unless visually confirmed.
