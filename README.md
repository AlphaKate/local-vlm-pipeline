# Local VLM Pipeline (Image / Video / YouTube -> English Story & Validated JSON)

100% local Map-Reduce pipeline running on **Ollama** (`http://127.0.0.1:11434`) with **`qwen2.5vl:3b`** (fast CPU default; `qwen3-vl:4b` also supported via `--map-model`/`--reduce-model`) and **FFmpeg**.
No images or frames are ever uploaded to the cloud. (Only the optional `fetch-youtube` command accesses the network to download a public test video into `input/videos/`.)

- **Live Results Viewer (GitHub Pages):** https://alphakate.github.io/local-vlm-pipeline/
- **System Architecture & Dynamic Flows:** See [ARCHITECTURE.md](./ARCHITECTURE.md)
- **Release History:** See [CHANGELOG.md](./CHANGELOG.md)

## Project Structure

```text
local-vlm-pipeline/
├── config.py                  # Paths, hardware-tuned defaults, auto-discovery of ffmpeg
├── pipeline.py                # CLI entrypoint (check, fetch-youtube, prepare, map, reduce, run)
├── requirements.txt           # pillow, pydantic, yt-dlp, pytest
├── src/
│   ├── ollama_client.py       # Strict localhost-only Ollama API client (no cloud endpoints)
│   ├── youtube_fetcher.py     # Optional yt-dlp downloader (<=720p, optional clip range)
│   ├── prepare_frames.py      # Stage 1: Natural sort/numbering + resize + ffmpeg extraction
│   ├── map_stage.py           # Stage 2: Factual frame analysis -> work/observations.jsonl (Idempotent/Resume)
│   ├── reduce_stage.py        # Stage 3 & 4: English story/script/event_log + validated JSON
│   └── schemas.py             # Pydantic schemas for Manifest, ObservationRecord, StructuredStoryOutput
├── tests/
│   └── test_acceptance.py     # Automated acceptance tests
├── input/
│   ├── images/                # Local images
│   └── videos/                # Local videos & downloaded YouTube test clips
├── work/
│   ├── frames/                # Prepared 0001.jpg, 0002.jpg, ...
│   ├── frames_manifest.json   # Chronological metadata & SHA-256 hashes
│   └── observations.jsonl     # Append-only crash-safe Map output
└── output/
    ├── story.md               # Final English Markdown output
    └── story.json             # Validated structured JSON output
```

## Quick Start (PowerShell)

Activate or invoke the project's virtual environment:

```powershell
$PY = ".\.venv\Scripts\python.exe"
```

### 0. Launch the Local Material 3 HTML GUI (Recommended)
```powershell
& $PY pipeline.py gui --port 8765
# Open http://127.0.0.1:8765 in your browser
```
Features in the GUI:
- **Configurable frame interval** (default **1 frame/second** persisted in `config.json`)
- **Analysis Objective Switcher:**
  - **Story (Default):** English Story / Script / Event Log
  - **Functional Analysis:** Built-in **Urban Traffic Monitor** (vehicle count, pedestrian count, traffic violations, persistent cross-frame target vehicle tracking e.g. `"vehicle turning right"`) + **Custom Functional Prompt**
- **Interactive Frame & Tracking Studio:** 1fps filmstrip scrubber, bounding-box & motion trajectory overlay on HTML5 Canvas, and click-drag **"Pin Target Vehicle on Frame"** to manually select a car for cross-frame tracking.

### 0b. Verify Environment via CLI
```powershell
& $PY pipeline.py check
```

### 4. Functional Urban Traffic Analysis via CLI
```powershell
# Prepare frames every 1 second (configured default)
& $PY pipeline.py prepare --video ".\input\videos\<file>.mp4" --interval 1.0 --max-frames 10 --max-side 640

# Run functional analysis + persistent tracking for right-turning vehicles
& $PY pipeline.py functional-map --preset urban_traffic --track-criteria "vehicle turning right" --reset
& $PY pipeline.py functional-reduce --out-name urban_traffic_report
```

### 1. Run End-to-End on a YouTube Test Clip (Recommended)
Downloads a 30-second slice (`00:00:00` to `00:00:30`, max 720p) to `input/videos/`, extracts frames every 3 seconds (up to 10 frames, resized to 768px for fast CPU inference), runs Map, and generates `output/story.md` + `output/story.json` in English:

```powershell
& $PY pipeline.py run `
  --youtube "https://www.youtube.com/watch?v=VIDEO_ID" `
  --yt-start 00:00:00 `
  --yt-end 00:00:30 `
  --interval 3 `
  --max-frames 10 `
  --mode story `
  --reset
```

### 2. Step-by-Step Workflow (Download Online -> Disconnect -> Run Offline)

```powershell
# (Online) Download YouTube clip locally
& $PY pipeline.py fetch-youtube "https://www.youtube.com/watch?v=VIDEO_ID" --start 00:00:00 --end 00:00:30

# --- You can now disconnect the internet ---

# Stage 1: Extract & resize chronological frames
& $PY pipeline.py prepare --video ".\input\videos\<file>.mp4" --interval 3 --max-frames 10

# Stage 2: Map (factual observations -> work/observations.jsonl, safe to stop & resume)
& $PY pipeline.py map --model qwen3-vl:4b --reset
# If interrupted, simply re-run without --reset to resume without duplicates:
& $PY pipeline.py map --model qwen3-vl:4b

# Stage 3 & 4: Reduce into English story / script / event_log + validated JSON
& $PY pipeline.py reduce --mode story --out-name my_story
& $PY pipeline.py reduce --mode script --out-name my_script
& $PY pipeline.py reduce --mode event_log --out-name my_log
```

### 3. Run on Local Images
Put images in `input/images/` and run:
```powershell
& $PY pipeline.py run --images ".\input\images" --mode story --reset
```

## Versioning & Releases
Every change carries a Semantic Version tracked in `VERSION`, `CHANGELOG.md`, CLI (`--version`), GUI Top App Bar, generated JSON/Markdown reports (`app_version`), and Git tags (`vX.Y.Z`):

```powershell
# Bump patch/minor/major, update CHANGELOG.md, commit, tag, and push to GitHub:
& $PY scripts\bump_version.py patch -m "Describe your change" --push
```

## Run Acceptance Tests
```powershell
& $PY -m pytest -v
```
