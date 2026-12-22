# Urban Traffic Violation Analysis

- **App Version:** `v1.3.0`
- **Analysis Type:** `functional` (`urban_traffic`)
- **Model:** `qwen2.5vl:3b`
- **Frames Analyzed:** `5`
- **Tracking Criteria:** `vehicle turning right`
- **Generated (UTC):** `2026-12-22T03:21:11.804908+00:00`

## Key Metrics Summary

| Metric | Value |
|---|---|
| Average Vehicles / Frame | **5.2** |
| Peak Vehicles in Area | **7** |
| Average Pedestrians / Frame | **0.0** |
| Peak Pedestrians in Area | **0** |
| Observed Traffic Violation Events | **1** |
| Tracked Target Objects | **5** |

## Executive Summary

This report analyzes the traffic violations at an urban intersection, focusing on vehicles turning right. The data indicates a peak vehicle count of 7, with a single possible violation event detected. The analysis reveals that vehicles are turning right in various frames, with some vehicles showing a consistent trajectory of turning right.

## Key Findings

- Peak vehicle count of 7 at the intersection.
- Single possible violation event detected, involving a vehicle blocking a marked crosswalk.
- All vehicles turning right show a consistent trajectory of turning right in the frames analyzed.

## Observed Traffic Violations

- **Frame `0003`** (2.0s) — `possible_violation` (medium confidence): vehicle — vehicle blocking marked crosswalk

## Persistent Target Tracks

- **`TRK-1`** (white sedan) — matched `turning right` across frames `0001` to `0005` (5 frames)
- **`TRK-2`** (blue car) — matched `turning right` across frames `0001` to `0005` (5 frames)
- **`TRK-3`** (black car) — matched `turning right` across frames `0001` to `0005` (5 frames)
- **`TRK-4`** (white car) — matched `turning right` across frames `0001` to `0005` (5 frames)
- **`TRK-5`** (white car) — matched `turning right` across frames `0001` to `0005` (5 frames)

## Recommendations

- Increase traffic enforcement efforts in the area.
- Install or enhance crosswalks to prevent vehicle obstruction.
- Promote awareness among drivers about the importance of following traffic rules.

## Speculations & Visual Limitations

- The analysis is based on a single frame per second, which may not capture all possible violations.
- The data may be limited by the specific criteria used for tracking vehicles turning right.
- The presence of only one violation event could indicate a need for more frequent or detailed monitoring.
