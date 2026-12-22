# Local YOLO11 + ByteTrack Traffic & Tracking Report

- **App Version:** `v1.7.0`
- **Analysis Type:** `functional` (`urban_traffic`)
- **Model:** `yolo11n-obb+bytetrack (local)`
- **Frames Analyzed:** `5`
- **Tracking Criteria:** `vehicle turning right`
- **Generated (UTC):** `2026-12-22T06:57:54.260412+00:00`

## Key Metrics Summary

| Metric | Value |
|---|---|
| Average Vehicles / Frame | **10.8** |
| Peak Vehicles in Area | **12** |
| Average Pedestrians / Frame | **0.0** |
| Peak Pedestrians in Area | **0** |
| Observed Traffic Violation Events | **0** |
| Tracked Target Objects | **1** |

## Executive Summary

Local offline YOLO11 + ByteTrack processed 5 1fps frames in 2.5s. Detected an average of 10.8 vehicles/frame (peak 12) and 0.0 pedestrians/frame (peak 0), tracking 11 persistent multi-frame objects (turning_right=0, turning_left=0, straight=1, stopped=10). No vehicle strictly matched 'vehicle turning right' in this clip; displaying top 1 longest-tracked active vehicles instead.

## Key Findings

- Total persistent multi-frame tracks: 11 (highlighted targets: 1)
- Vehicle maneuvers: 0 turning right, 0 turning left, 1 straight, 10 stopped
- Peak vehicles observed simultaneously: 12 (avg 10.8/frame)
- Peak pedestrians observed simultaneously: 0 (avg 0.0/frame)
- Total CPU processing time: 2.5s (100% local & offline)

## Persistent Target Tracks

- **`TRK-11`** (gray car) — matched `active tracked car (straight)` across frames `0003` to `0005` (3 frames)

## Recommendations

- Click any TRK-N badge below or in the Frame Studio to highlight its exact moving trajectory across frames.
- Combine with Story Reduce (qwen2.5vl:3b) for high-level scene narration and OCR captions.

## Speculations & Visual Limitations

- Top-down aerial angles with very small distant cars may miss tiny vehicles below ~12px.
- Traffic violations require lane/signal geometry calibration and are therefore left empty unless visually confirmed.
