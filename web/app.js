/* Local VLM Studio — Interactive Material 3 Frontend */

const IS_STATIC = Boolean(window.STATIC_SNAPSHOT);

const state = {
  data: null,
  staticMode: IS_STATIC,
  activeRunId: null,
  sourceType: "video",
  analysisType: "story",
  storyMode: "story",
  functionalPreset: "urban_traffic",
  currentFrameIdx: 0,
  playTimer: null,
  pollTimer: null,
  pinMode: false,
  dragStart: null,
  dragCurrent: null,
  manualSeeds: [],
  selectedTrackId: null,
  currentReportJson: null,
};

const $ = (id) => document.getElementById(id);

function showSnackbar(msg) {
  const el = $("snackbar");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showSnackbar._t);
  showSnackbar._t = setTimeout(() => el.classList.remove("show"), 3200);
}

async function apiGet(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function apiPost(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function getActiveRun() {
  const runs = (state.data && state.data.runs) || [];
  if (!runs.length) return null;
  if (state.activeRunId) {
    const found = runs.find((r) => r.run_id === state.activeRunId);
    if (found) return found;
  }
  return runs[0];
}

function frameImgUrl(frame) {
  const run = getActiveRun();
  const ver = (frame.sha256 || "").slice(0, 6);
  if (run) {
    const prefix = state.staticMode ? "./runs" : "/runs";
    return `${prefix}/${encodeURIComponent(run.run_id)}/frames/${frame.file}?v=${ver}`;
  }
  const base = state.staticMode ? "./frames" : "/frames";
  return `${base}/${frame.file}?v=${ver}`;
}

function outputFileUrl(jsonFile) {
  const run = getActiveRun();
  if (run) {
    const prefix = state.staticMode ? "./runs" : "/runs";
    return `${prefix}/${encodeURIComponent(run.run_id)}/outputs/${jsonFile}`;
  }
  return state.staticMode ? `./data/outputs/${jsonFile}` : `/api/output/${jsonFile}`;
}

function getActiveRunFps() {
  const run = getActiveRun();
  if (run) {
    if (run.fps) return Number(run.fps);
    if (run.manifest && run.manifest.fps) return Number(run.manifest.fps);
    if (run.interval_sec) return Math.round((1 / Number(run.interval_sec)) * 10) / 10;
  }
  const m = state.data && state.data.manifest;
  if (m && m.fps) return Number(m.fps);
  if (m && m.interval_sec) return Math.round((1 / Number(m.interval_sec)) * 10) / 10;
  return 4;
}

function updatePlayButtonLabel() {
  const btn = $("btnPlayPause");
  if (!btn) return;
  if (state.playTimer) {
    btn.textContent = "Pause";
  } else {
    btn.textContent = `Play ${getActiveRunFps()}fps`;
  }
}

function renderRunSelector() {
  const runs = (state.data && state.data.runs) || [];
  const bar = $("runBar");
  const sel = $("runSelect");
  const linkWrap = $("sourceUrlWrap");
  const linkEl = $("sourceUrlLink");
  const linkTxt = $("sourceUrlText");

  if (!runs.length) {
    bar.classList.add("hidden");
    return;
  }

  bar.classList.remove("hidden");
  sel.innerHTML = "";
  runs.forEach((r) => {
    const opt = document.createElement("option");
    opt.value = r.run_id;
    const fc = (r.manifest && r.manifest.frame_count) || 0;
    const rFps = r.fps || (r.manifest && r.manifest.fps) || (r.interval_sec ? Math.round((1 / r.interval_sec) * 10) / 10 : 1);
    opt.textContent = `${r.title} (${fc}f @ ${rFps}fps)`;
    sel.appendChild(opt);
  });

  const active = getActiveRun();
  state.activeRunId = active.run_id;
  sel.value = active.run_id;
  updatePlayButtonLabel();

  if (active.source_url) {
    linkWrap.classList.remove("hidden");
    linkEl.href = active.source_url;
    linkTxt.textContent = active.source_url;
  } else {
    linkWrap.classList.add("hidden");
  }
}

/* ---------- State Hydration ---------- */

async function refreshState() {
  try {
    let data;
    if (state.staticMode) {
      data = await apiGet("./data/state.json");
    } else {
      try {
        data = await apiGet("/api/state");
      } catch (_) {
        state.staticMode = true;
        data = await apiGet("./data/state.json");
      }
    }
    state.data = data;
    if (state.staticMode || data.static_snapshot) {
      state.staticMode = true;
      document.body.classList.add("static-viewer");
    }
    if (data.version && $("versionBadge")) {
      $("versionBadge").textContent = `v${data.version}`;
    }
    renderHealth(data.health);
    populateControls(data);
    renderRunSelector();
    renderFilmstrip();
    renderCurrentFrame();
    const activeRun = getActiveRun();
    renderOutputsSelector(activeRun ? activeRun.outputs : data.outputs);
    renderJobStatus(data.job);

    if (!state.staticMode && data.job && data.job.running) {
      startPollingJob();
    }
  } catch (err) {
    showSnackbar(`Failed to load studio state: ${err.message}`);
  }
}

function renderHealth(health) {
  const pill = $("privacyPill");
  const txt = $("ollamaStatusText");
  if (state.staticMode) {
    pill.className = "m3-status-chip m3-status-chip--ok";
    const stamp = state.data && state.data.snapshot_created_at
      ? new Date(state.data.snapshot_created_at).toLocaleString()
      : "Snapshot";
    txt.textContent = `Results Viewer · Updated ${stamp}`;
    return;
  }
  if (health.ollama_ok) {
    pill.className = "m3-status-chip m3-status-chip--ok";
    txt.textContent = `100% Local · Ollama (${health.models.length} models)`;
  } else {
    pill.className = "m3-status-chip m3-status-chip--err";
    txt.textContent = "Ollama unreachable at 127.0.0.1:11434";
  }

  const ff = $("ffmpegPill");
  ff.className = health.ffmpeg
    ? "m3-status-chip m3-status-chip--ok"
    : "m3-status-chip m3-status-chip--err";
  ff.textContent = health.ffmpeg ? "FFmpeg Ready" : "FFmpeg Missing";
}

function populateControls(data) {
  const cfg = data.config || {};
  if (!populateControls._initialized) {
    const fpsVal = cfg.fps ?? (cfg.interval_sec ? Math.round((1 / cfg.interval_sec) * 10) / 10 : 4);
    $("fpsInput").value = fpsVal;
    $("maxFrames").value = cfg.max_frames ?? 60;
    $("maxSide").value = cfg.max_side ?? 640;
    $("trackCriteria").value = cfg.track_criteria || "vehicle turning right";
    $("customPrompt").value = cfg.custom_prompt || "";
    setAnalysisType(cfg.analysis_type || "story");
    setStoryMode(cfg.story_mode || "story");
    setFunctionalPreset(cfg.functional_preset || "urban_traffic");
    syncFpsChips(fpsVal);
    populateControls._initialized = true;
  }

  const videoSel = $("videoSelect");
  const prevVid = videoSel.value;
  videoSel.innerHTML = "";
  const vids = data.inputs.videos || [];
  if (!vids.length) {
    videoSel.innerHTML = '<option value="">No videos in input/videos/</option>';
  } else {
    vids.forEach((v) => {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      videoSel.appendChild(opt);
    });
    if (prevVid && vids.includes(prevVid)) videoSel.value = prevVid;
  }

  $("imagesCountLabel").textContent = String(data.inputs.images_count || 0);

  const modelSel = $("modelSelect");
  const prevModel = modelSel.value;
  modelSel.innerHTML = "";
  const models = data.health.models || [];
  const list = models.length ? models : [cfg.map_model || "qwen2.5vl:3b"];
  list.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    modelSel.appendChild(opt);
  });
  modelSel.value = prevModel && list.includes(prevModel) ? prevModel : (list.includes(cfg.map_model) ? cfg.map_model : list[0]);
}

/* ---------- Mode & Config Controls ---------- */

function setSourceType(type) {
  state.sourceType = type;
  document.querySelectorAll("#sourceSegment .m3-segmented__btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.source === type);
  });
  $("sourceVideoGroup").classList.toggle("hidden", type !== "video");
  $("sourceYoutubeGroup").classList.toggle("hidden", type !== "youtube");
  $("sourceImagesGroup").classList.toggle("hidden", type !== "images");
}

function setAnalysisType(type) {
  state.analysisType = type;
  document.querySelectorAll("#analysisTypeSegment .m3-segmented__btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.type === type);
  });
  $("storyOptions").classList.toggle("hidden", type !== "story");
  $("functionalOptions").classList.toggle("hidden", type !== "functional");
  $("modeBadge").textContent = type === "story" ? "Story (Default)" : "Functional Analytics";
}

function setStoryMode(mode) {
  state.storyMode = mode;
  document.querySelectorAll("#storyModeChips .m3-chip").forEach((c) => {
    c.classList.toggle("active", c.dataset.storyMode === mode);
  });
}

function setFunctionalPreset(preset) {
  state.functionalPreset = preset;
  document.querySelectorAll("#presetChips .m3-chip").forEach((c) => {
    c.classList.toggle("active", c.dataset.preset === preset);
  });
}

function syncFpsChips(val) {
  document.querySelectorAll("#fpsChips .m3-chip").forEach((c) => {
    c.classList.toggle("active", Number(c.dataset.fps) === Number(val));
  });
}

/* ---------- Frame Filmstrip & Interactive Canvas Overlay ---------- */

function getFrames() {
  const run = getActiveRun();
  if (run && run.manifest && run.manifest.frames) return run.manifest.frames;
  return (state.data && state.data.manifest && state.data.manifest.frames) || [];
}

function getFuncObsForFrame(frameId) {
  const run = getActiveRun();
  const list = (run ? run.functional_observations : (state.data && state.data.functional_observations)) || [];
  return list.find((r) => r.frame_id === frameId) || null;
}

function getStoryObsForFrame(frame) {
  const run = getActiveRun();
  const list = (run ? run.story_observations : (state.data && state.data.story_observations)) || [];
  if (!list.length) return null;
  const fid = typeof frame === "string" ? frame : frame.frame_id;
  const ts = typeof frame === "object" && frame.timestamp_sec !== null && frame.timestamp_sec !== undefined ? Number(frame.timestamp_sec) : null;
  if (ts !== null) {
    let best = null;
    let bestDelta = 1.5;
    list.forEach((r) => {
      const rts = (r.timestamps_sec && r.timestamps_sec[0] !== undefined && r.timestamps_sec[0] !== null) ? Number(r.timestamps_sec[0]) : null;
      if (rts !== null) {
        const d = Math.abs(rts - ts);
        if (d < bestDelta) {
          bestDelta = d;
          best = r;
        }
      }
    });
    if (best) return best;
  }
  return list.find((r) => (r.frame_ids || []).includes(fid)) || null;
}

function renderFilmstrip() {
  const strip = $("filmstrip");
  const frames = getFrames();
  strip.innerHTML = "";
  if (!frames.length) {
    $("frameCounterLabel").textContent = "No frames prepared";
    $("frameImage").classList.add("hidden");
    $("emptyStage").classList.remove("hidden");
    return;
  }

  if (state.currentFrameIdx >= frames.length) state.currentFrameIdx = 0;

  frames.forEach((f, idx) => {
    const fObs = getFuncObsForFrame(f.frame_id);
    const thumb = document.createElement("div");
    thumb.className = "m3-thumb" + (idx === state.currentFrameIdx ? " active" : "");
    const decimals = getActiveRunFps() > 1 ? 2 : 1;
    const ts = f.timestamp_sec !== null && f.timestamp_sec !== undefined ? `${f.timestamp_sec.toFixed(decimals)}s` : `#${f.frame_id}`;
    const badge = fObs ? `🚗${fObs.vehicle_count} 🚶${fObs.pedestrian_count}` : f.frame_id;
    thumb.innerHTML = `
      <img src="${frameImgUrl(f)}" alt="Frame ${f.frame_id}" loading="lazy" />
      <div class="m3-thumb__meta"><span>${ts}</span><span>${badge}</span></div>
    `;
    thumb.addEventListener("click", () => {
      state.currentFrameIdx = idx;
      renderFilmstrip();
      renderCurrentFrame();
    });
    strip.appendChild(thumb);
  });
}

function renderCurrentFrame() {
  const frames = getFrames();
  const img = $("frameImage");
  if (!frames.length) return;

  const frame = frames[state.currentFrameIdx];
  const decimals = getActiveRunFps() > 1 ? 2 : 1;
  const ts = frame.timestamp_sec !== null && frame.timestamp_sec !== undefined ? ` · ${frame.timestamp_sec.toFixed(decimals)}s` : "";
  $("frameCounterLabel").textContent = `Frame ${frame.frame_id} / ${frames.length}${ts}`;
  $("inspectorFrameId").textContent = `[${frame.frame_id}]${ts}`;

  $("emptyStage").classList.add("hidden");
  img.classList.remove("hidden");
  img.onload = () => drawOverlay();
  img.src = frameImgUrl(frame);

  renderFrameInspector(frame);
  if (img.complete) drawOverlay();
}

function drawOverlay() {
  const img = $("frameImage");
  const canvas = $("overlayCanvas");
  const frames = getFrames();
  if (!frames.length || !img.clientWidth || !img.clientHeight) return;

  canvas.width = img.clientWidth;
  canvas.height = img.clientHeight;
  canvas.style.width = `${img.clientWidth}px`;
  canvas.style.height = `${img.clientHeight}px`;

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const frame = frames[state.currentFrameIdx];
  const fObs = getFuncObsForFrame(frame.frame_id);

  const sx = canvas.width / 1000;
  const sy = canvas.height / 1000;

  const showVeh = $("layerVehicles").checked;
  const showPed = $("layerPedestrians").checked;
  const showViol = $("layerViolations").checked;
  const showTracks = $("layerTracks").checked;

  function drawBox(bbox, color, label, dashed = false, thick = 2) {
    if (!bbox || bbox.length !== 4) return;
    const [x1, y1, x2, y2] = bbox;
    const rx = x1 * sx;
    const ry = y1 * sy;
    const rw = (x2 - x1) * sx;
    const rh = (y2 - y1) * sy;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = thick;
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.strokeRect(rx, ry, rw, rh);

    if (label) {
      const fontSize = canvas.width < 460 ? 10 : 11;
      ctx.font = `600 ${fontSize}px 'Google Sans', Roboto, sans-serif`;
      const tw = ctx.measureText(label).width + 8;
      const th = fontSize + 6;
      const ly = Math.max(0, ry - th);
      const lx = Math.max(0, Math.min(canvas.width - tw, rx));
      ctx.fillStyle = color;
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, lx + 4, ly + fontSize + 1);
    }
    ctx.restore();
  }

  if (fObs) {
    // 1. Detected Objects (blue for vehicles, green for pedestrians, compact ID labels)
    (fObs.detected_objects || []).forEach((obj) => {
      if (obj.is_target) return; // drawn prominently in tracks layer
      if (obj.category === "vehicle" && !showVeh) return;
      if (obj.category === "pedestrian" && !showPed) return;
      const color = obj.category === "pedestrian" ? "#188038" : "#1a73e8";
      const idTag = obj.track_id ? `${obj.track_id} ` : "";
      const m = obj.maneuver && obj.maneuver !== "unknown" && obj.maneuver !== "straight" ? ` (${obj.maneuver})` : "";
      drawBox(obj.bbox_1000, color, `${idTag}${obj.label}${m}`, false, 2);
    });

    // 2. Traffic Violations
    if (showViol) {
      (fObs.traffic_violations || []).forEach((v) => {
        drawBox(v.bbox_1000, "#d93025", `⚠ ${v.violation_type}`, true, 3);
      });
    }

    // 3. Tracked Targets + Historical Trajectory Polyline across earlier frames
    if (showTracks) {
      const activeRun = getActiveRun();
      const allFunc = (activeRun ? activeRun.functional_observations : (state.data && state.data.functional_observations)) || [];
      const activeIds = new Set((fObs.tracked_targets || []).map((t) => t.track_id));

      activeIds.forEach((tid) => {
        if (state.selectedTrackId && state.selectedTrackId !== tid) return;
        const pts = [];
        allFunc.forEach((rec) => {
          if (rec.frame_id > frame.frame_id) return;
          const match = (rec.tracked_targets || []).find((t) => t.track_id === tid && t.bbox_1000);
          if (match) {
            const [x1, y1, x2, y2] = match.bbox_1000;
            pts.push({ x: ((x1 + x2) / 2) * sx, y: ((y1 + y2) / 2) * sy, fid: rec.frame_id });
          }
        });

        if (pts.length > 1) {
          ctx.save();
          ctx.strokeStyle = "#f9ab00";
          ctx.lineWidth = 3;
          ctx.setLineDash([6, 4]);
          ctx.beginPath();
          pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
          ctx.stroke();
          pts.forEach((p) => {
            ctx.fillStyle = "#e37400";
            ctx.beginPath();
            ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
            ctx.fill();
          });
          ctx.restore();
        }
      });

      (fObs.tracked_targets || []).forEach((t) => {
        if (state.selectedTrackId && state.selectedTrackId !== t.track_id) return;
        const mTag = t.maneuver && t.maneuver !== "unknown" ? ` · ${t.maneuver}` : "";
        drawBox(t.bbox_1000, "#e37400", `★ ${t.track_id}${mTag}`, false, 3);
      });
    }
  }

  // 4. User-pinned manual seed targets
  state.manualSeeds.forEach((seed) => {
    if (!seed.frame_id || seed.frame_id === frame.frame_id) {
      drawBox(seed.bbox_1000, "#9334e6", `PIN ${seed.track_id}: ${seed.description}`, true, 3);
    }
  });

  // 5. Live drag rectangle when pinning
  if (state.dragStart && state.dragCurrent) {
    const x = Math.min(state.dragStart.x, state.dragCurrent.x);
    const y = Math.min(state.dragStart.y, state.dragCurrent.y);
    const w = Math.abs(state.dragCurrent.x - state.dragStart.x);
    const h = Math.abs(state.dragCurrent.y - state.dragStart.y);
    ctx.save();
    ctx.strokeStyle = "#9334e6";
    ctx.fillStyle = "rgba(147, 52, 230, 0.18)";
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 3]);
    ctx.fillRect(x, y, w, h);
    ctx.strokeRect(x, y, w, h);
    ctx.restore();
  }
}

function renderFrameInspector(frame) {
  const pills = $("inspectorKpiPills");
  const body = $("frameInspectorBody");
  const fObs = getFuncObsForFrame(frame.frame_id);
  const sObs = getStoryObsForFrame(frame);

  pills.innerHTML = "";
  body.innerHTML = "";

  if (fObs) {
    pills.innerHTML = `
      <span class="m3-badge m3-badge--primary">Vehicles: ${fObs.vehicle_count}</span>
      <span class="m3-badge">Pedestrians: ${fObs.pedestrian_count}</span>
      <span class="m3-badge">Violations: ${(fObs.traffic_violations || []).length}</span>
      <span class="m3-badge">Tracked: ${(fObs.tracked_targets || []).length}</span>
    `;
    const violHtml = (fObs.traffic_violations || []).length
      ? fObs.traffic_violations.map((v) => `<li><strong>${v.violation_type}</strong> (${v.confidence}): ${v.vehicle_description} — ${v.evidence}</li>`).join("")
      : "<li class='subtle'>No violations observed in this frame.</li>";

    const trkHtml = (fObs.tracked_targets || []).length
      ? fObs.tracked_targets.map((t) => `<li><strong>${t.track_id}</strong> (${t.status}, ${t.maneuver}): ${t.description}</li>`).join("")
      : "<li class='subtle'>No tracked target matched in this frame.</li>";

    body.innerHTML = `
      <div class="m3-subcard">
        <h4 class="m3-title-small">Functional Summary</h4>
        <p class="m3-body-small">${fObs.frame_summary}</p>
        ${fObs.custom_findings && fObs.custom_findings.length ? `<ul class="m3-body-small">${fObs.custom_findings.map((x) => `<li>${x}</li>`).join("")}</ul>` : ""}
      </div>
      <div class="m3-subcard">
        <h4 class="m3-title-small">Tracked Targets</h4>
        <ul class="m3-body-small">${trkHtml}</ul>
      </div>
      <div class="m3-subcard">
        <h4 class="m3-title-small">Traffic Violations</h4>
        <ul class="m3-body-small">${violHtml}</ul>
      </div>
    `;
  } else if (sObs) {
    pills.innerHTML = `<span class="m3-badge m3-badge--primary">Story Observation</span>`;
    body.innerHTML = `
      <div class="m3-subcard">
        <h4 class="m3-title-small">Factual Summary</h4>
        <p class="m3-body-small">${sObs.factual_summary}</p>
      </div>
      <div class="m3-subcard">
        <h4 class="m3-title-small">Setting &amp; Objects</h4>
        <p class="m3-body-small"><strong>Setting:</strong> ${sObs.setting}</p>
        <p class="m3-body-small"><strong>Objects:</strong> ${(sObs.objects || []).join(", ") || "—"}</p>
      </div>
    `;
  } else {
    body.innerHTML = '<p class="m3-body-small subtle">No VLM observation yet for this frame. Click <strong>Run Local Analysis</strong> on the left.</p>';
  }
}

/* ---------- Manual Target Pinning on Canvas ---------- */

function renderPinnedTargets() {
  const box = $("pinnedTargetsBox");
  const list = $("pinnedTargetsList");
  if (!state.manualSeeds.length) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  list.innerHTML = "";
  state.manualSeeds.forEach((s) => {
    const chip = document.createElement("span");
    chip.className = "m3-chip active";
    chip.textContent = `${s.track_id} @${s.frame_id}: ${s.description}`;
    list.appendChild(chip);
  });
}

function setupCanvasPinning() {
  const canvas = $("overlayCanvas");

  $("btnPinMode").addEventListener("click", () => {
    if (!getFrames().length) {
      showSnackbar("Extract frames first before pinning a target vehicle.");
      return;
    }
    state.pinMode = !state.pinMode;
    $("btnPinMode").classList.toggle("active", state.pinMode);
    canvas.classList.toggle("drawing", state.pinMode);
    if (state.pinMode) {
      setAnalysisType("functional");
      showSnackbar("Drag a rectangle over a vehicle on the frame to pin it for cross-frame tracking.");
    }
  });

  canvas.addEventListener("pointerdown", (e) => {
    if (!state.pinMode) return;
    e.preventDefault();
    if (canvas.setPointerCapture) canvas.setPointerCapture(e.pointerId);
    const rect = canvas.getBoundingClientRect();
    state.dragStart = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    state.dragCurrent = { ...state.dragStart };
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!state.pinMode || !state.dragStart) return;
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    state.dragCurrent = {
      x: Math.max(0, Math.min(canvas.width, e.clientX - rect.left)),
      y: Math.max(0, Math.min(canvas.height, e.clientY - rect.top)),
    };
    drawOverlay();
  });

  const finishDrag = () => {
    if (!state.pinMode || !state.dragStart || !state.dragCurrent) return;
    const x1 = Math.round((Math.min(state.dragStart.x, state.dragCurrent.x) / canvas.width) * 1000);
    const y1 = Math.round((Math.min(state.dragStart.y, state.dragCurrent.y) / canvas.height) * 1000);
    const x2 = Math.round((Math.max(state.dragStart.x, state.dragCurrent.x) / canvas.width) * 1000);
    const y2 = Math.round((Math.max(state.dragStart.y, state.dragCurrent.y) / canvas.height) * 1000);
    state.dragStart = null;
    state.dragCurrent = null;

    if (x2 - x1 < 12 || y2 - y1 < 12) {
      drawOverlay();
      return;
    }

    const frames = getFrames();
    const frame = frames[state.currentFrameIdx];
    const desc = prompt("Describe this pinned target (e.g. 'white car turning right'):", $("trackCriteria").value || "target vehicle");
    if (desc !== null) {
      const tid = `TRK-${state.manualSeeds.length + 1}`;
      state.manualSeeds.push({
        track_id: tid,
        frame_id: frame.frame_id,
        description: desc.trim() || "pinned vehicle",
        matched_criteria: $("trackCriteria").value.trim() || desc.trim(),
        bbox_1000: [x1, y1, x2, y2],
      });
      renderPinnedTargets();
      showSnackbar(`Pinned ${tid} on frame ${frame.frame_id}. Tap Setup → Run Local Analysis to track.`);
    }

    state.pinMode = false;
    $("btnPinMode").classList.remove("active");
    canvas.classList.remove("drawing");
    drawOverlay();
  };

  canvas.addEventListener("pointerup", finishDrag);
  canvas.addEventListener("pointercancel", finishDrag);
  window.addEventListener("pointerup", finishDrag);
}

/* ---------- Reports & Analytics Dashboard ---------- */

function renderOutputsSelector(outputs) {
  const sel = $("outputSelect");
  const prev = sel.value;
  sel.innerHTML = "";
  if (!outputs || !outputs.length) {
    sel.innerHTML = '<option value="">No reports yet</option>';
    return;
  }
  outputs.forEach((o) => {
    const opt = document.createElement("option");
    opt.value = o.json_file;
    opt.textContent = `[${o.mode}] ${o.title} (${o.name})`;
    sel.appendChild(opt);
  });
  sel.value = prev && outputs.some((o) => o.json_file === prev) ? prev : outputs[0].json_file;
  loadSelectedReport(sel.value);
}

async function loadSelectedReport(jsonFile) {
  if (!jsonFile) return;
  try {
    const report = await apiGet(outputFileUrl(jsonFile));
    state.currentReportJson = report;
    $("jsonViewer").textContent = JSON.stringify(report, null, 2);

    const isFunctional = report.analysis_type === "functional";
    $("functionalDashboard").classList.toggle("hidden", !isFunctional);

    if (isFunctional) {
      renderFunctionalDashboard(report);
    } else {
      renderStoryReport(report);
    }
  } catch (err) {
    showSnackbar(`Could not load report: ${err.message}`);
  }
}

function renderFunctionalDashboard(r) {
  $("kpiGrid").innerHTML = `
    <div class="m3-kpi-card"><div class="m3-kpi-card__value">${r.avg_vehicle_count}</div><div class="m3-kpi-card__label">Avg Vehicles / Frame</div></div>
    <div class="m3-kpi-card"><div class="m3-kpi-card__value">${r.peak_vehicle_count}</div><div class="m3-kpi-card__label">Peak Vehicles</div></div>
    <div class="m3-kpi-card"><div class="m3-kpi-card__value m3-kpi-card__value--ok">${r.avg_pedestrian_count}</div><div class="m3-kpi-card__label">Avg Pedestrians / Frame</div></div>
    <div class="m3-kpi-card"><div class="m3-kpi-card__value m3-kpi-card__value--ok">${r.peak_pedestrian_count}</div><div class="m3-kpi-card__label">Peak Pedestrians</div></div>
    <div class="m3-kpi-card"><div class="m3-kpi-card__value m3-kpi-card__value--warn">${r.total_violation_events}</div><div class="m3-kpi-card__label">Observed Violations</div></div>
    <div class="m3-kpi-card"><div class="m3-kpi-card__value">${(r.tracks || []).length}</div><div class="m3-kpi-card__label">Tracked Targets</div></div>
  `;

  // Simple offline SVG grouped bar chart
  const rows = r.per_frame_metrics || [];
  const maxVal = Math.max(1, ...rows.map((x) => Math.max(x.vehicle_count, x.pedestrian_count)));
  const barW = 48;
  const svgW = Math.max(320, rows.length * barW + 40);
  const svgH = 150;
  let bars = "";
  rows.forEach((row, i) => {
    const x = 24 + i * barW;
    const vh = Math.round((row.vehicle_count / maxVal) * 100);
    const ph = Math.round((row.pedestrian_count / maxVal) * 100);
    bars += `
      <rect x="${x}" y="${115 - vh}" width="14" height="${vh}" rx="3" fill="#0b57d0"></rect>
      <rect x="${x + 17}" y="${115 - ph}" width="14" height="${ph}" rx="3" fill="#146c2e"></rect>
      <text x="${x + 15}" y="132" text-anchor="middle" font-size="10" fill="#5f6368">${row.frame_id}</text>
    `;
  });
  $("metricsChart").innerHTML = `
    <svg width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}">
      <line x1="16" y1="115" x2="${svgW - 10}" y2="115" stroke="#c4c7c5" />
      ${bars}
    </svg>
    <div class="m3-caption">Blue = Vehicles · Green = Pedestrians</div>
  `;

  // Persistent Tracks list
  const tracks = r.tracks || [];
  if (!tracks.length) {
    $("tracksList").innerHTML = '<p class="m3-body-small subtle">No target objects matched the tracking criteria.</p>';
  } else {
    $("tracksList").innerHTML = tracks
      .map(
        (t) => `
        <div class="m3-info-banner" style="margin-bottom:6px; cursor:pointer" data-track-jump="${t.first_frame_id}" data-track-id="${t.track_id}">
          <strong>★ ${t.track_id} — ${t.description}</strong>
          <span class="m3-caption">Matched: "${t.matched_criteria}" · Frames ${t.first_frame_id} → ${t.last_frame_id} (${t.frame_count} frames)</span>
        </div>`
      )
      .join("");
    $("tracksList").querySelectorAll("[data-track-jump]").forEach((el) => {
      el.addEventListener("click", () => {
        state.selectedTrackId = el.dataset.trackId;
        jumpToFrameId(el.dataset.trackJump);
        showSnackbar(`Highlighting track ${state.selectedTrackId} on frame ${el.dataset.trackJump}`);
      });
    });
  }

  // Violations table
  const viols = r.violations || [];
  if (!viols.length) {
    $("violationsTable").innerHTML = '<p class="m3-body-small subtle">No traffic violations directly observed.</p>';
  } else {
    $("violationsTable").innerHTML = `
      <table class="m3-table">
        <thead><tr><th>Frame</th><th>Violation</th><th>Vehicle</th><th>Confidence</th><th>Evidence</th></tr></thead>
        <tbody>
          ${viols
            .map(
              (v) => `<tr data-viol-frame="${v.frame_id}">
                <td><code>${v.frame_id}</code></td>
                <td><strong>${v.violation_type}</strong></td>
                <td>${v.vehicle_description}</td>
                <td>${v.confidence}</td>
                <td>${v.evidence}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
    $("violationsTable").querySelectorAll("[data-viol-frame]").forEach((tr) => {
      tr.addEventListener("click", () => jumpToFrameId(tr.dataset.violFrame));
    });
  }

  $("reportNarrativeView").innerHTML = `
    <h3>${r.title}</h3>
    <p>${r.executive_summary}</p>
    ${(r.key_findings || []).length ? `<h4>Key Findings</h4><ul>${r.key_findings.map((f) => `<li>${f}</li>`).join("")}</ul>` : ""}
    ${(r.speculations_and_limits || []).length ? `<h4>Visual Limitations</h4><ul>${r.speculations_and_limits.map((s) => `<li>${s}</li>`).join("")}</ul>` : ""}
  `;
}

function renderStoryReport(r) {
  const scenesHtml = (r.scenes || [])
    .map(
      (s) => `<div class="m3-subcard" style="margin-bottom:10px">
        <strong>Scene ${s.scene_number}: ${s.heading} (${(s.frame_ids || []).join(", ")})</strong>
        <p class="m3-body-small">${s.text}</p>
      </div>`
    )
    .join("");
  const specHtml = (r.speculations || []).length
    ? `<h4>Explicit Speculations</h4><ul>${r.speculations.map((x) => `<li>[Speculation] ${x}</li>`).join("")}</ul>`
    : `<p class="m3-caption">No ungrounded speculations recorded.</p>`;

  $("reportNarrativeView").innerHTML = `
    <h3>${r.title}</h3>
    <p><strong>Summary:</strong> ${r.summary}</p>
    <p>${r.narrative}</p>
    ${scenesHtml}
    ${specHtml}
  `;
}

function jumpToFrameId(frameId) {
  const frames = getFrames();
  const idx = frames.findIndex((f) => f.frame_id === frameId);
  if (idx >= 0) {
    state.currentFrameIdx = idx;
    activateTab("viewer");
    renderFilmstrip();
    renderCurrentFrame();
  }
}

/* ---------- Background Job Runner & Polling ---------- */

function renderJobStatus(job) {
  const card = $("jobStatusCard");
  if (!job || (job.stage === "idle" && !(job.logs || []).length)) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");
  $("jobStageLabel").textContent = job.running ? `Running: ${job.stage}` : `Status: ${job.stage}`;
  $("jobProgressText").textContent = job.total ? `${job.progress} / ${job.total}` : job.stage;
  const pct = job.total ? Math.min(100, Math.round((job.progress / job.total) * 100)) : (job.running ? 25 : 100);
  $("jobProgressBar").style.width = `${pct}%`;
  $("jobLogBox").textContent = (job.logs || []).join("\n");
  $("jobLogBox").scrollTop = $("jobLogBox").scrollHeight;

  $("btnRunAnalysis").disabled = !!job.running;
  $("btnPrepare").disabled = !!job.running;
}

function startPollingJob() {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(async () => {
    try {
      const job = await apiGet("/api/job");
      renderJobStatus(job);
      if (!job.running) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        await refreshState();
        if (job.error) {
          showSnackbar(`Job error: ${job.error}`);
        } else if (job.last_output_name) {
          showSnackbar(`Analysis complete! Saved ${job.last_output_name}.json`);
          const targetFile = `${job.last_output_name}.json`;
          if ($("outputSelect").querySelector(`option[value="${targetFile}"]`)) {
            $("outputSelect").value = targetFile;
            loadSelectedReport(targetFile);
          }
          activateTab("insights");
        } else {
          showSnackbar("Frames prepared at configured interval.");
        }
      }
    } catch (_) {
      // transient
    }
  }, 1500);
}

function collectRunPayload() {
  const fpsVal = Number($("fpsInput").value) || 4.0;
  return {
    source_type: state.sourceType,
    video_file: $("videoSelect").value,
    youtube_url: $("youtubeUrl").value.trim(),
    yt_start: $("ytStart").value.trim(),
    yt_end: $("ytEnd").value.trim(),
    fps: fpsVal,
    interval_sec: Math.round((1.0 / fpsVal) * 10000) / 10000,
    max_frames: Number($("maxFrames").value) || 60,
    max_side: Number($("maxSide").value) || 640,
    map_model: $("modelSelect").value,
    reduce_model: $("modelSelect").value,
    analysis_type: state.analysisType,
    story_mode: state.storyMode,
    functional_preset: state.functionalPreset,
    track_criteria: $("trackCriteria").value.trim(),
    custom_prompt: $("customPrompt").value.trim(),
    manual_seeds: state.manualSeeds,
    reset: $("chkReset").checked,
    prepare_first: $("chkPrepareFirst").checked,
  };
}

/* ---------- Navigation & Events ---------- */

function activateMobileView(viewName) {
  document.body.dataset.mobileView = viewName;
  document.querySelectorAll("#mobileBottomNav .m3-bottom-nav__item").forEach((b) => {
    b.classList.toggle("active", b.dataset.mobileView === viewName);
  });
  if (viewName !== "config") {
    activateTab(viewName);
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function activateTab(tabName) {
  document.querySelectorAll(".m3-tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === tabName));
  document.querySelectorAll(".m3-tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  document.body.dataset.mobileView = tabName;
  document.querySelectorAll("#mobileBottomNav .m3-bottom-nav__item").forEach((b) => {
    b.classList.toggle("active", b.dataset.mobileView === tabName);
  });
  if (tabName === "viewer") setTimeout(drawOverlay, 60);
}

function bindEvents() {
  // Theme toggle
  $("themeToggle").addEventListener("click", () => {
    const html = document.documentElement;
    html.dataset.theme = html.dataset.theme === "dark" ? "light" : "dark";
  });

  // Tabs & Mobile Bottom Nav
  document.querySelectorAll(".m3-tab").forEach((t) => {
    t.addEventListener("click", () => activateTab(t.dataset.tab));
  });
  document.querySelectorAll("#mobileBottomNav .m3-bottom-nav__item").forEach((b) => {
    b.addEventListener("click", () => activateMobileView(b.dataset.mobileView));
  });
  document.body.dataset.mobileView = "viewer";
  document.querySelectorAll("#mobileBottomNav .m3-bottom-nav__item").forEach((b) => {
    b.classList.toggle("active", b.dataset.mobileView === "viewer");
  });

  // Segmented controls
  document.querySelectorAll("#sourceSegment .m3-segmented__btn").forEach((b) => {
    b.addEventListener("click", () => setSourceType(b.dataset.source));
  });
  document.querySelectorAll("#analysisTypeSegment .m3-segmented__btn").forEach((b) => {
    b.addEventListener("click", () => setAnalysisType(b.dataset.type));
  });

  // Chips
  document.querySelectorAll("#fpsChips .m3-chip").forEach((c) => {
    c.addEventListener("click", () => {
      $("fpsInput").value = c.dataset.fps;
      syncFpsChips(c.dataset.fps);
    });
  });
  $("fpsInput").addEventListener("input", (e) => syncFpsChips(e.target.value));

  document.querySelectorAll("#storyModeChips .m3-chip").forEach((c) => {
    c.addEventListener("click", () => setStoryMode(c.dataset.storyMode));
  });
  document.querySelectorAll("#presetChips .m3-chip").forEach((c) => {
    c.addEventListener("click", () => setFunctionalPreset(c.dataset.preset));
  });
  document.querySelectorAll("#trackQuickChips .m3-chip").forEach((c) => {
    c.addEventListener("click", () => {
      $("trackCriteria").value = c.dataset.track;
    });
  });

  $("btnClearPins").addEventListener("click", () => {
    state.manualSeeds = [];
    renderPinnedTargets();
    drawOverlay();
  });

  // Layer checkboxes
  ["layerVehicles", "layerPedestrians", "layerViolations", "layerTracks"].forEach((id) => {
    $(id).addEventListener("change", () => {
      state.selectedTrackId = null;
      drawOverlay();
    });
  });

  // Playback controls
  $("btnPrevFrame").addEventListener("click", () => {
    const frames = getFrames();
    if (!frames.length) return;
    state.currentFrameIdx = (state.currentFrameIdx - 1 + frames.length) % frames.length;
    renderFilmstrip();
    renderCurrentFrame();
  });

  $("btnNextFrame").addEventListener("click", () => {
    const frames = getFrames();
    if (!frames.length) return;
    state.currentFrameIdx = (state.currentFrameIdx + 1) % frames.length;
    renderFilmstrip();
    renderCurrentFrame();
  });

  $("btnPlayPause").addEventListener("click", () => {
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
      updatePlayButtonLabel();
      return;
    }
    const frames = getFrames();
    if (!frames.length) return;
    const msPerFrame = Math.max(80, Math.round(1000 / Math.max(0.2, getActiveRunFps())));
    state.playTimer = setInterval(() => {
      state.currentFrameIdx = (state.currentFrameIdx + 1) % frames.length;
      renderFilmstrip();
      renderCurrentFrame();
    }, msPerFrame);
    updatePlayButtonLabel();
  });

  // Config & Pipeline actions
  $("btnSaveConfig").addEventListener("click", async () => {
    try {
      await apiPost("/api/config", collectRunPayload());
      showSnackbar("Saved configuration to config.json");
    } catch (err) {
      showSnackbar(`Save failed: ${err.message}`);
    }
  });

  $("btnPrepare").addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/prepare", collectRunPayload());
      renderJobStatus(res.job);
      startPollingJob();
    } catch (err) {
      showSnackbar(err.message);
    }
  });

  $("btnRunAnalysis").addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/run", collectRunPayload());
      renderJobStatus(res.job);
      startPollingJob();
    } catch (err) {
      showSnackbar(err.message);
    }
  });

  $("runSelect").addEventListener("change", (e) => {
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
    state.activeRunId = e.target.value;
    state.currentFrameIdx = 0;
    state.selectedTrackId = null;
    renderRunSelector();
    renderFilmstrip();
    renderCurrentFrame();
    const activeRun = getActiveRun();
    renderOutputsSelector(activeRun ? activeRun.outputs : []);
  });

  $("outputSelect").addEventListener("change", (e) => loadSelectedReport(e.target.value));
  $("btnCopyJson").addEventListener("click", async () => {
    if (!state.currentReportJson) return;
    await navigator.clipboard.writeText(JSON.stringify(state.currentReportJson, null, 2));
    showSnackbar("JSON copied to clipboard");
  });

  window.addEventListener("resize", () => drawOverlay());
  setupCanvasPinning();
}

bindEvents();
refreshState();
