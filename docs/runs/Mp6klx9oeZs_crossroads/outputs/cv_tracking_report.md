# Local YOLO11 + ByteTrack Traffic & Tracking Report

- **App Version:** `v1.9.0`
- **Analysis Type:** `functional` (`urban_traffic`)
- **Model:** `yolo11n-obb+bytetrack (local)`
- **Frames Analyzed:** `40`
- **Tracking Criteria:** `vehicle turning right`
- **Generated (UTC):** `2026-12-22T10:12:45.152867+00:00`

## Key Metrics Summary

| Metric | Value |
|---|---|
| Average Vehicles / Frame | **12.85** |
| Peak Vehicles in Area | **15** |
| Average Pedestrians / Frame | **0.0** |
| Peak Pedestrians in Area | **0** |
| Observed Traffic Violation Events | **0** |
| Tracked Target Objects | **5** |

## Executive Summary

Local offline YOLO11 + ByteTrack processed 40 frames at 4.0 fps in 7.0s. Detected an average of 12.85 vehicles/frame (peak 15) and 0.0 pedestrians/frame (peak 0), tracking 22 persistent multi-frame objects (turning_right=0, turning_left=0, straight=10, stopped=12). No vehicle strictly matched 'vehicle turning right' in this clip; displaying top 5 longest-tracked active vehicles instead.

## Key Findings

- Total persistent multi-frame tracks: 22 (highlighted targets: 5)
- Vehicle maneuvers: 0 turning right, 0 turning left, 10 straight, 12 stopped
- Peak vehicles observed simultaneously: 15 (avg 12.85/frame)
- Peak pedestrians observed simultaneously: 0 (avg 0.0/frame)
- Total CPU processing time: 7.0s (100% local & offline)

## Persistent Target Tracks

- **`TRK-12`** (gray car) — matched `active tracked car (straight)` across frames `0020` to `0034` (15 frames)
- **`TRK-13`** (red car) — matched `active tracked car (straight)` across frames `0014` to `0026` (13 frames)
- **`TRK-14`** (black car) — matched `active tracked car (straight)` across frames `0006` to `0017` (12 frames)
- **`TRK-15`** (gray car) — matched `active tracked car (straight)` across frames `0027` to `0036` (10 frames)
- **`TRK-16`** (red car) — matched `active tracked car (straight)` across frames `0020` to `0029` (9 frames)

## Recommendations

- Click any TRK-N badge below or in the Frame Studio to highlight its exact moving trajectory across frames.
- Combine with Story Reduce (qwen2.5vl:3b) for high-level scene narration and OCR captions.

## Speculations & Visual Limitations

- Top-down aerial angles with very small distant cars may miss tiny vehicles below ~12px.
- Traffic violations require lane/signal geometry calibration and are therefore left empty unless visually confirmed.
