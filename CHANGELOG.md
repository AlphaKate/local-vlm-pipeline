# Changelog

All notable changes to **Local VLM Pipeline** are documented in this file.
This project follows [Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.

## [v1.9.0] - 2026-12-22
### Added
- Configurable frame sampling rate in **Frames Per Second (`fps`)** across `config.py` (`DEFAULT_FPS = 4.0`), `config.json`, `prepare_frames.py`, `pipeline.py --fps`, `cv_tracker.py`, and the Material 3 GUI (FPS quick-select chips `1/2/4/6 fps` + dynamic playback speed `Play 4fps` matching each video's configured FPS).
- Re-extracted the entire 3-video database at **4 fps** (`0.25s` per frame) and re-ran 100% local **YOLO11-OBB + ByteTrack** for ultra-smooth multi-frame vehicle tracking trajectories.
- Nearest-timestamp Story observation alignment in `web/app.js` so high-FPS frames seamlessly display matching Story annotations alongside real-time tracking overlays.

## [v1.8.0] - 2026-12-22
### Added
- 100% local & offline Computer Vision detection + multi-object tracking module (`src/cv_tracker.py` & `pipeline.py track`) powered by **YOLO11-OBB (DOTAv1 aerial model) + ByteTrack** on CPU-only PyTorch (~2.5s–8s per video, zero cloud/telemetry).
- Deterministic geometric maneuver classifier (`turning_right`, `turning_left`, `straight`, `stopped`) computed from real cross-frame ByteTrack trajectories.
- Generated real pixel-accurate bounding boxes, persistent `TRK-N` IDs, and trajectory trails across the multi-video database (e.g., 30 persistent tracks & 4 right turns on `UvQiPkycrBs`; 11 persistent tracks on `Mp6klx9oeZs`).
- Updated `ARCHITECTURE.md` with the Hybrid Local CV + Local VLM architecture and added unit tests for geometric maneuver classification.

## [v1.7.0] - 2026-12-22
### Changed
- Fixed mobile horizontal overflow caused by wide filmstrip and URL elements inside CSS Grid (`min-width: 0; max-width: 100vw; overflow-x: hidden`).
- Locked the Frames Studio view into a single full-viewport (`100dvh`) layout on both iPhone Safari and desktop Static Viewer so the top bar, video selector + compact `YouTube ↗` button, flexible frame canvas, filmstrip, frame summary, and full-width bottom navigation all fit cleanly on screen with zero outer page scrolling.

## [v1.6.0] - 2026-12-22
### Added
- Comprehensive English software architecture document (`ARCHITECTURE.md`) featuring Mermaid system architecture diagrams, end-to-end dynamic execution sequence diagram, cross-frame vehicle tracking state machine, crash-safe Resume flowchart, dual-mode live/static GUI routing diagram, Pydantic ER data model, and measured CPU latency benchmark chart.
- Linked `ARCHITECTURE.md`, `CHANGELOG.md`, and live GitHub Pages URL from `README.md`.

## [v1.5.0] - 2026-12-22
### Added
- Added third analyzed video to the preserved multi-video database: **Dubai Road Sky View** (`m3jxoEXnAxQ`, 1fps frames, local Map-Reduce English story & validated JSON, clickable YouTube source URL in GUI).
- Updated GitHub Pages static Results Viewer (`docs/`) with all 3 preserved videos selectable side-by-side.

## [v1.4.1] - 2026-12-22
### Fixed
- Read `run_meta.json` with `utf-8-sig` in `src/export_pages.py` so both preserved videos display their exact titles and clickable YouTube source URLs cleanly on GitHub Pages.

## [v1.4.0] - 2026-12-22
### Added
- Multi-video run archive (`work/runs/<run_id>/`) preserving all previously analyzed videos, frames, observations, and reports side-by-side without overwriting earlier runs.
- Material 3 **Analyzed Video** selector bar and clickable **Source Video Link** (YouTube URL) displayed directly in both the local GUI and GitHub Pages Results Viewer.
- Added full 1fps (17-frame) local analysis of YouTube Short `UvQiPkycrBs` alongside the preserved Crossroads Traffic Aerial View run (`Mp6klx9oeZs`).

## [v1.3.0] - 2026-12-22
### Added
- Static Results Viewer mode for GitHub Pages (`src/export_pages.py` and `pipeline.py export-pages`) exporting `docs/` with relative asset paths, `.nojekyll`, frames, observations, and validated JSON reports.
- Automatic `STATIC_SNAPSHOT` detection in `web/app.js` & `web/styles.css` presenting a clean read-only Google Material 3 mobile/desktop results studio (Frames + Tracking Canvas, KPI Insights Dashboard, and JSON Viewer) with zero backend calls required.
- Live Urban Traffic Monitor 1fps sample analysis exported to `docs/` for iPhone viewing via GitHub Pages.

## [v1.2.0] - 2026-12-22
### Added
- Mobile & iPhone Safari UX optimization: Material 3 bottom navigation bar (`Setup`, `Frames`, `Insights`, `JSON`), safe-area insets for iPhone notch/home bar, 44px touch targets, 16px inputs to prevent iOS auto-zoom, and "Add to Home Screen" web-app meta tags.
- Unified Pointer Events (`pointerdown`/`pointermove`/`pointerup` + `touch-action: none`) for finger-drag target vehicle pinning directly on iPhone Safari.
- Optional `--pin` passcode protection with Material 3 unlock screen and `HttpOnly` session cookie for safe LAN or remote tunnel testing from mobile devices.
- Automatic LAN IP URL display when launching `pipeline.py gui --host 0.0.0.0`.

## [v1.1.0] - 2026-12-22
### Added
- Centralized semantic versioning via `VERSION` file and `APP_VERSION` in `config.py`.
- `CHANGELOG.md` tracking all releases and changes.
- Automated version bump helper (`scripts/bump_version.py`) to increment `patch`/`minor`/`major`, update `CHANGELOG.md`, commit, and create annotated Git tags (`vX.Y.Z`).
- `pipeline.py --version` CLI flag and version reporting in `pipeline.py check`.
- `app_version` metadata stamped into all generated JSON & Markdown story and functional reports.
- Live version badge (`v1.1.0`) displayed in the Material 3 GUI Top App Bar and `/api/state`.
- Automated acceptance test validating version consistency across `VERSION`, CLI, outputs, and GUI API.

## [v1.0.0] - 2026-12-22
### Added
- Initial 100% local Map-Reduce VLM pipeline on Ollama (`qwen2.5vl:3b` CPU-optimized default + `qwen3-vl:4b` support) with strict `localhost` privacy enforcement.
- Stage 1 frame preparation (`prepare_frames.py`) with configurable 1-second default interval (`DEFAULT_INTERVAL_SEC = 1.0`), natural sorting, resizing, and FFmpeg video extraction.
- Optional local YouTube clip downloader (`youtube_fetcher.py`) via `yt-dlp`.
- Stage 2 idempotent/resumable Map (`work/observations.jsonl`) and Stage 3–4 English Reduce (`story`, `script`, `event_log`) with Pydantic-validated JSON + Markdown outputs.
- Functional Visual Analytics (`functional_stage.py`) including **Urban Traffic Monitor** (vehicle/pedestrian counts, visible traffic violations, normalized `bbox_1000`, persistent cross-frame target vehicle tracking `TRK-N`) and custom functional prompts.
- Local Google Material Design 3 HTML GUI (`gui_server.py`, `web/`) with interactive Canvas bounding-box & trajectory overlays and manual target vehicle pinning.
- Automated acceptance test suite (`tests/test_acceptance.py`).
