# Local VLM Pipeline — Software Architecture

> **Version:** `v1.9.0`  
> **Runtime:** Python 3.12 · Local Ollama (`127.0.0.1:11434`) · Local YOLO11-OBB + ByteTrack (CPU PyTorch) · FFmpeg (Configurable FPS, default `4 fps`) · Google Material Design 3 Web App  
> **Primary Goal:** 100% local, offline-capable hybrid visual intelligence combining **YOLO11-OBB + ByteTrack** (real-time aerial/street vehicle detection & persistent tracking) with **Local VLM (`qwen2.5vl:3b`)** (grounded English storytelling, OCR, and high-level scene understanding).

---

## 1. Architectural Principles

1. **Strict Local Privacy Boundary:** Every VLM inference call is restricted to loopback addresses (`localhost`, `127.0.0.1`, `::1`) via `validate_local_url()` in `src/ollama_client.py` with HTTP proxies explicitly disabled (`ProxyHandler({})`). Local media directories (`input/`, `work/`, `output/`) are excluded by `.gitignore`.
2. **Map-Reduce Separation:** Instead of sending dozens of high-resolution frames in a single multimodal request (which exhausts RAM/CPU and increases hallucinations), heavy vision inference runs frame-by-frame (**Map**) into append-only JSONL records, followed by fast text-only synthesis (**Reduce**).
3. **Crash-Safe Idempotency & Resume:** Every Map record is keyed by a deterministic content hash (`frame_id + sha256[:8] + config_signature`) and immediately flushed + `fsync`ed to disk. Re-running after interruption skips completed frames with zero duplicates.
4. **Hardware-Tuned CPU Execution:** Designed for CPU-only execution (tested on Intel Core i7-10710U, 32 GB RAM) using downscaled JPEG frames (`max_side=640..768`), non-thinking `qwen2.5vl:3b` as default, stripped compact JSON schemas, and `num_ctx=8192`.
5. **Dual-Mode Presentation (Live Local GUI + Static GitHub Pages):** The exact same Material Design 3 frontend runs live against `gui_server.py` on localhost AND as a zero-backend static results viewer on GitHub Pages for frictionless iPhone Safari viewing.

---

## 2. High-Level System Architecture

```mermaid
flowchart TB
    subgraph INPUT["1. Input Layer"]
        YT["Optional YouTube URL\n(src/youtube_fetcher.py + yt-dlp)"]
        VID["Local Videos\n(input/videos/*.mp4)"]
        IMG["Local Image Folders\n(input/images/*)"]
        YT --> VID
    end

    subgraph PREP["2. Stage 1 — Frame Preparation"]
        PF["src/prepare_frames.py\nFFmpeg (1fps default) + Pillow Resize"]
        MAN["work/runs/<run_id>/\nframes/0001..NNNN.jpg\nframes_manifest.json + run_meta.json"]
        VID --> PF
        IMG --> PF
        PF --> MAN
    end

    subgraph COMPUTE["3. Stage 2 & 3 — Local VLM Compute (100% Offline)"]
        direction TB
        CLI["LocalOllamaClient\n(src/ollama_client.py)\nLocalhost Guard + Compact Schema + Retry"]
        OLLAMA["Local Ollama Daemon\nhttp://127.0.0.1:11434\nqwen2.5vl:3b / qwen3-vl:4b"]

        SMAP["Story Map\n(src/map_stage.py)"]
        SOBS["observations.jsonl\n(Append-only, Resumable)"]
        SRED["Story Reduce\n(src/reduce_stage.py)\nstory / script / event_log"]

        FMAP["Functional Map + Tracker\n(src/functional_stage.py)\nCounts, Violations, BBoxes, TRK-N"]
        FOBS["functional_observations.jsonl\n(Append-only, Resumable)"]
        FRED["Functional Reduce\nDeterministic KPIs + Report"]

        MAN --> SMAP
        MAN --> FMAP
        SMAP <--> CLI
        FMAP <--> CLI
        SRED <--> CLI
        FRED <--> CLI
        CLI <--> OLLAMA

        SMAP --> SOBS --> SRED
        FMAP --> FOBS --> FRED
    end

    subgraph ARTIFACTS["4. Validated Outputs (Pydantic v2)"]
        OUT["output/*.json + output/*.md\n(Version-stamped StructuredStoryOutput\n& FunctionalReportOutput)"]
        SRED --> OUT
        FRED --> OUT
    end

    subgraph UI["5. Presentation & Delivery Layer"]
        SRV["Live Local GUI Server\n(gui_server.py · 127.0.0.1:8765)\nREST API + Background Jobs + Optional PIN"]
        EXP["Static Exporter\n(src/export_pages.py)\nBuilds docs/ Snapshot"]
        GHP["GitHub Pages Static Viewer\n(docs/index.html + docs/runs/*)\niPhone Safari / Desktop Read-Only"]
        WEB["Google Material Design 3 App\n(web/index.html, styles.css, app.js)\nMulti-Video Selector + Canvas Overlay"]

        OUT --> SRV
        MAN --> SRV
        WEB --> SRV
        OUT --> EXP
        MAN --> EXP
        WEB --> EXP
        EXP --> GHP
    end
```

---

## 3. Codebase Module Map

| Path | Layer | Responsibility | Key Inputs / Outputs |
|---|---|---|---|
| `pipeline.py` | CLI Orchestrator | Subcommands: `check`, `gui`, `fetch-youtube`, `prepare`, `map`, `reduce`, `functional-map`, `functional-reduce`, `run`, `export-pages`, `--version` | CLI flags → invokes stage modules |
| `config.py` | Configuration | Paths, `APP_VERSION` (from `VERSION`), `DEFAULT_INTERVAL_SEC = 1.0`, `config.json` persistence, automatic `ffmpeg` discovery | `VERSION`, `config.json` → runtime settings |
| `src/ollama_client.py` | Inference Client | Enforces localhost-only URLs, strips verbose JSON schema descriptions, sets `num_ctx=8192`, parses `<think>`/fences, validates via Pydantic with retries | Prompts + base64 JPEG → validated Pydantic model |
| `src/schemas.py` | Data Contracts | Strict Pydantic v2 models + coercion validators for 3B robustness (`_coerce_str_list`, `_normalize_bbox`, `app_version` stamping) | Raw JSON → validated domain models |
| `src/youtube_fetcher.py` | Ingestion (Optional) | Downloads public test clips (`<=720p`, optional `--start`/`--end`) via `yt-dlp` + auto-injects `ffmpeg` into `PATH` | YouTube URL → `input/videos/*.mp4` |
| `src/prepare_frames.py` | Stage 1 (Prepare) | Natural image sorting, EXIF orientation, Pillow downscaling, FFmpeg fixed-interval (1fps) or scene-threshold extraction + SHA-256 hashing | Video / image folder → `frames/*.jpg` + `frames_manifest.json` |
| `src/map_stage.py` | Stage 2 (Story Map) | Frame-by-frame (or 2–4 frame window) factual visual extraction with crash-safe resume & zero duplicates | `frames_manifest.json` → `observations.jsonl` |
| `src/reduce_stage.py` | Stage 3–4 (Story Reduce) | Compacts observations (1 line/frame), groups into concise English scenes (`story`, `script`, `event_log`), marks explicit speculations | `observations.jsonl` → `*.json` + `*.md` |
| `src/functional_stage.py` | Stage 2–4 (VLM Functional) | VLM-driven custom prompts & violation analysis, cross-frame reconciliation, deterministic KPI aggregation | `frames_manifest.json` → `functional_observations.jsonl` → report `.json`/`.md` |
| `src/cv_tracker.py` | Stage 2–4 (Local CV Tracking) | 100% offline **YOLO11-OBB (DOTAv1 aerial) + ByteTrack** on CPU PyTorch; smooth ~6fps video tracking mapped to 1fps manifest frames + deterministic geometric maneuver classification (`turning_right`/`turning_left`/`straight`/`stopped`) | Local `.mp4` + `models/yolo11n-obb.pt` → `functional_observations.jsonl` + `cv_tracking_report.json` |
| `gui_server.py` | Local Web Server | Stdlib `ThreadingHTTPServer`, background job manager (`PipelineJobManager`), multi-run file serving, optional `--pin` cookie lock | HTTP requests → JSON API & `web/*` |
| `web/index.html`, `styles.css`, `app.js` | Frontend (Material 3) | Responsive Google Material Design 3 SPA, desktop tabs + iPhone bottom navigation, HTML5 Canvas bounding boxes & trajectories, touch pointer target pinning, dual live/static data loading | `/api/state` or `./data/state.json` → interactive UI |
| `src/export_pages.py` | Static Publisher | Exports all preserved runs in `work/runs/*` into self-contained `docs/` with relative paths and `window.STATIC_SNAPSHOT = true` | `work/runs/*` + `web/*` → `docs/` |
| `scripts/bump_version.py` | Release Tooling | Bumps SemVer (`patch`/`minor`/`major`), updates `VERSION` + `CHANGELOG.md`, commits, creates annotated Git tags | CLI args → tagged Git release |
| `tests/test_acceptance.py` | Verification | 11 automated acceptance tests (privacy guard, resume/idempotency, FFmpeg extraction, tracking continuity, PIN auth, static export, version consistency) | `pytest -v` |

---

## 4. Dynamic Execution Flows

### 4.1 End-to-End Pipeline Sequence (Chat / CLI → Local Ollama → GitHub Pages)

```mermaid
sequenceDiagram
    autonumber
    actor User as User (iPhone / Desktop)
    participant CLI as pipeline.py
    participant Prep as prepare_frames.py (FFmpeg)
    participant Map as map_stage / functional_stage
    participant Client as LocalOllamaClient
    participant Ollama as Local Ollama (127.0.0.1:11434)
    participant Reduce as reduce_stage / functional_reduce
    participant Export as export_pages.py
    participant Pages as GitHub Pages (docs/)

    User->>CLI: Submit video URL + mode (story or functional) + 1fps
    CLI->>Prep: Extract frames at interval_sec = 1.0, max_side = 640
    Prep-->>CLI: frames/0001..NNNN.jpg + frames_manifest.json (SHA-256)

    loop For each frame (chronological)
        CLI->>Map: Process frame i
        Map->>Map: Check item_key in *.jsonl (Resume check)
        alt Already processed
            Map-->>CLI: Skip frame (0 VLM calls, rebuild track state)
        else New frame
            Map->>Client: chat_structured(image_b64, compact_schema, active_tracks)
            Client->>Ollama: POST /api/chat (local loopback, no proxy, num_ctx=8192)
            Ollama-->>Client: JSON response
            Client->>Client: Strip think tags + Pydantic validate (retry on error)
            Client-->>Map: Validated Map response
            Map->>Map: Reconcile TRK-N IDs (if functional) + append & fsync JSONL
        end
    end

    CLI->>Reduce: Synthesize all observations
    Reduce->>Reduce: Compute deterministic KPIs (functional) / compact 1-line log (story)
    Reduce->>Client: chat_structured(text_only, compact_schema)
    Client->>Ollama: POST /api/chat (text-only synthesis)
    Ollama-->>Client: Validated JSON report
    Reduce-->>CLI: Write output/*.json + output/*.md (stamped vX.Y.Z)

    CLI->>Export: export-pages (bundle all work/runs/* into docs/)
    Export-->>Pages: git push main --tags -> HTTPS Static Viewer
    User->>Pages: Open https://alphakate.github.io/local-vlm-pipeline/ on iPhone Safari
```

---

### 4.2 Cross-Frame Vehicle Tracking & State Machine (`src/functional_stage.py`)

When running in **Functional Analysis (`urban_traffic` or `custom_functional`)**, target vehicles (matching criteria such as `"vehicle turning right"` or pinned manually by finger-drag on the GUI Canvas) maintain persistent IDs (`TRK-1`, `TRK-2`, ...) across consecutive 1fps frames.

```mermaid
flowchart LR
    PREV["Frame t-1 Active Tracks\nTRK-1: white sedan\nbbox=[400,500,480,570]"] --> PROMPT["Compact Track Context\nInjected into Frame t Prompt"]
    SEED["Optional Manual GUI Pin\n(Finger/Mouse Box on Canvas)"] --> PROMPT
    PROMPT --> VLM["Local VLM Inference\nReturns detected_objects +\ntracked_targets + bbox_1000"]
    VLM --> MATCH["_reconcile_tracks()\n1. Exact TRK-N ID match\n2. Spatial IoU > 0.15\n3. Center Distance < 220\n4. Description overlap"]
    MATCH --> UPDATE["Update Active Track Registry\n+ Sync is_target & track_id\nonto detected_objects"]
    UPDATE --> NEXT["Persist to functional_observations.jsonl\n& Feed into Frame t+1"]
```

```mermaid
stateDiagram-v2
    [*] --> Unmatched
    Unmatched --> NewlyMatched : Matches track_criteria\nor Manual GUI Pin\n(Assign TRK-N)
    NewlyMatched --> Continuing : Spatial IoU > 0.15 or\nCenter Dist < 220 in Frame t+1
    Continuing --> Continuing : Re-matched in next 1fps frame\n(Trajectory point appended)
    Continuing --> Exited : Target leaves frame\n(status = exited)
    Exited --> [*]
```

---

### 4.3 Crash-Safe Idempotency & Resume Flow

```mermaid
flowchart TD
    START["Start Map Stage"] --> LOAD["Load existing JSONL lines\ninto dict keyed by item_key"]
    LOAD --> KEY["Compute deterministic item_key\nframe:ID:sha256[:8]:cfg_sig"]
    KEY --> CHECK{"item_key in\nexisting dict?"}
    CHECK -- "Yes (Resumed)" --> SKIP["Skip VLM call\nRestore track state if functional"]
    CHECK -- "No (New)" --> INFER["Call Local Ollama VLM\n+ Pydantic Validation"]
    INFER --> WRITE["Append JSON line\nfile.flush() + os.fsync()"]
    SKIP --> MORE{"More frames?"}
    WRITE --> MORE
    MORE -- "Yes" --> KEY
    MORE -- "No" --> DONE["All frames persisted\nZero duplicates guaranteed"]
```

---

### 4.4 Dual-Mode Frontend Routing (`web/app.js`)

```mermaid
flowchart LR
    BOOT["Browser opens index.html"] --> DETECT{"window.STATIC_SNAPSHOT\n=== true?"}
    DETECT -- "Yes (GitHub Pages)" --> STATIC["Static Results Viewer Mode\n- Fetch ./data/state.json\n- Images: ./runs/<id>/frames/*.jpg\n- Reports: ./runs/<id>/outputs/*.json\n- Hide Setup Sidebar & Live Controls"]
    DETECT -- "No (Local Server)" --> LIVE["Live Local Studio Mode\n- Fetch /api/state (fallback to static)\n- Images: /runs/<id>/frames/*.jpg\n- POST /api/prepare, /api/run, /api/config\n- Poll /api/job every 1.5s\n- Enable Canvas Touch Pinning"]
    STATIC --> RENDER["Shared Material Design 3 UI\n- Multi-Video Selector + YouTube Link\n- 1fps Filmstrip + Canvas Overlays\n- Story / Functional KPI Dashboard\n- Desktop Tabs & iPhone Bottom Nav"]
    LIVE --> RENDER
```

---

## 5. Core Data Model (`src/schemas.py`)

```mermaid
erDiagram
    RUN_ARCHIVE ||--|| FRAMES_MANIFEST : contains
    RUN_ARCHIVE ||--o{ OBSERVATION_RECORD : "story map"
    RUN_ARCHIVE ||--o{ FUNCTIONAL_OBSERVATION : "functional map"
    RUN_ARCHIVE ||--o{ STRUCTURED_STORY_OUTPUT : "story reduce"
    RUN_ARCHIVE ||--o{ FUNCTIONAL_REPORT_OUTPUT : "functional reduce"

    FRAMES_MANIFEST ||--|{ FRAME_INFO : lists
    FUNCTIONAL_OBSERVATION ||--o{ DETECTED_OBJECT : detects
    FUNCTIONAL_OBSERVATION ||--o{ TRAFFIC_VIOLATION : flags
    FUNCTIONAL_OBSERVATION ||--o{ TRACKED_TARGET_MATCH : tracks

    STRUCTURED_STORY_OUTPUT ||--o{ SCENE_BEAT : segments
    FUNCTIONAL_REPORT_OUTPUT ||--o{ TRACK_SUMMARY : aggregates
    TRACK_SUMMARY ||--|{ TRACK_POINT : trajectory

    FRAME_INFO {
        string frame_id
        string file
        float timestamp_sec
        int width
        int height
        string sha256
    }

    OBSERVATION_RECORD {
        string item_key
        string setting
        string factual_summary
        list visible_text
        float elapsed_sec
    }

    FUNCTIONAL_OBSERVATION {
        string item_key
        string frame_id
        int vehicle_count
        int pedestrian_count
        string preset
        string track_criteria
    }

    TRACKED_TARGET_MATCH {
        string track_id
        string description
        string status
        string maneuver
        list bbox_1000
    }
```

---

## 6. Measured CPU Performance & Optimization Profile

All benchmarks below were measured locally on the target hardware (**Windows 11 Pro · Intel Core i7-10710U 6C/12T · 32 GB RAM · Intel UHD integrated GPU -> 100% CPU inference**).

```mermaid
xychart-beta
    title "Measured Local Inference Latency on i7-10710U CPU (Seconds)"
    x-axis ["2.5vl Story Map", "2.5vl Story Reduce", "2.5vl Func Reduce", "2.5vl Func Map", "3-vl Thinking Map"]
    y-axis "Seconds (lower is faster)" 0 --> 260
    bar [52, 70, 76, 125, 247]
```

### Benchmark Breakdown & Engineering Optimizations

| Pipeline Stage / Model | Measured Latency | Key Optimization Applied |
|---|---|---|
| `qwen2.5vl:3b` — Story Map (1 frame, 640px) | **~50–57 s / frame** | Non-thinking VLM, 640px JPEG resize, compact schema (`_compact_schema`) |
| `qwen2.5vl:3b` — Functional Map (counts + bboxes + 5 tracks) | **~119–132 s / frame** | `num_ctx=8192`, compact 1-line active-track context, safe Pydantic defaults |
| `qwen2.5vl:3b` — Story Reduce (16 frames) | **~70 s total** | 1-line-per-frame observation summary (-65% prompt tokens), 3–5 grouped scenes, `num_predict=1024` |
| `qwen2.5vl:3b` — Functional Reduce (5 frames) | **~76 s total** | All numerical KPIs (avg/peak vehicles, pedestrians, trajectories) computed deterministically in Python |
| `qwen3-vl:4b` — Story Map (thinking enabled) | **~247 s / frame** | Optional high-detail model via `--map-model qwen3-vl:4b`; slower on CPU due to internal `<think>` chains |

---

## 7. Security, Privacy & Versioning Architecture

- **Loopback Enforcement:** `LocalOllamaClient` rejects any non-local host with `LocalPrivacyError` (verified by `test_local_privacy_enforcement`).
- **Path Traversal Guard:** `gui_server.py` resolves all served frames, assets, run files, and reports through `_safe_child()` restricting access strictly inside authorized base directories.
- **Optional Remote PIN Gate:** Launching `pipeline.py gui --pin <CODE>` protects all HTML and `/api/*` routes via constant-time `hmac.compare_digest` verification and `HttpOnly; SameSite=Lax` cookies.
- **Public vs. Private Data Split:** Raw videos (`input/`), working files (`work/`), and local outputs (`output/`) stay strictly local (`.gitignore`). Only explicitly exported test snapshots (`docs/`) are pushed when publishing to GitHub Pages.
- **Semantic Versioning:** Every change increments `VERSION`, appends to `CHANGELOG.md`, stamps `app_version` into every JSON/Markdown output, updates the GUI header badge, and creates an annotated Git tag (`vX.Y.Z`) via `scripts/bump_version.py`.
