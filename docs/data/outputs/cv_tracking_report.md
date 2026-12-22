# Local YOLO11 + ByteTrack Traffic & Tracking Report

- **App Version:** `v1.7.0`
- **Analysis Type:** `functional` (`urban_traffic`)
- **Model:** `yolo11n-obb+bytetrack (local)`
- **Frames Analyzed:** `17`
- **Tracking Criteria:** `vehicle turning right`
- **Generated (UTC):** `2026-12-22T06:58:02.320020+00:00`

## Key Metrics Summary

| Metric | Value |
|---|---|
| Average Vehicles / Frame | **9.06** |
| Peak Vehicles in Area | **18** |
| Average Pedestrians / Frame | **0.0** |
| Peak Pedestrians in Area | **0** |
| Observed Traffic Violation Events | **0** |
| Tracked Target Objects | **4** |

## Executive Summary

Local offline YOLO11 + ByteTrack processed 17 1fps frames in 8.0s. Detected an average of 9.06 vehicles/frame (peak 18) and 0.0 pedestrians/frame (peak 0), tracking 30 persistent multi-frame objects (turning_right=4, turning_left=0, straight=16, stopped=10).

## Key Findings

- Total persistent multi-frame tracks: 30 (highlighted targets: 4)
- Vehicle maneuvers: 4 turning right, 0 turning left, 16 straight, 10 stopped
- Peak vehicles observed simultaneously: 18 (avg 9.06/frame)
- Peak pedestrians observed simultaneously: 0 (avg 0.0/frame)
- Total CPU processing time: 8.0s (100% local & offline)

## Persistent Target Tracks

- **`TRK-6`** (gray bus/truck) — matched `vehicle turning right` across frames `0010` to `0016` (7 frames)
- **`TRK-11`** (gray bus/truck) — matched `vehicle turning right` across frames `0012` to `0017` (4 frames)
- **`TRK-25`** (gray car) — matched `vehicle turning right` across frames `0001` to `0002` (2 frames)
- **`TRK-26`** (black car) — matched `vehicle turning right` across frames `0002` to `0003` (2 frames)

## Recommendations

- Click any TRK-N badge below or in the Frame Studio to highlight its exact moving trajectory across frames.
- Combine with Story Reduce (qwen2.5vl:3b) for high-level scene narration and OCR captions.

## Speculations & Visual Limitations

- Top-down aerial angles with very small distant cars may miss tiny vehicles below ~12px.
- Traffic violations require lane/signal geometry calibration and are therefore left empty unless visually confirmed.
