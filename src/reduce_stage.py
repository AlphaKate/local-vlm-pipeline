"""Stage 3 & 4 (Reduce): Combine Map observations into an English story/script + validated JSON."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from config import DEFAULT_REDUCE_MODEL, OBSERVATIONS_PATH, OUTPUT_DIR
from src.map_stage import load_existing_observations
from src.ollama_client import LocalOllamaClient
from src.schemas import ObservationRecord, ReduceModelResponse, StructuredStoryOutput

ReduceMode = Literal["story", "script", "event_log"]

MODE_INSTRUCTIONS: dict[ReduceMode, str] = {
    "story": (
        "Write a cohesive, vivid yet strictly grounded short story / narrative in English "
        "following the chronological flow of the observations. Cite supporting frame IDs like [0001]."
    ),
    "script": (
        "Write a video narration / voiceover script in English broken into chronological scenes "
        "with clear headings, visual cues, and timestamp ranges when available."
    ),
    "event_log": (
        "Write a strictly factual, chronological event log in English summarizing every observed "
        "change without dramatic embellishment."
    ),
}

REDUCE_SYSTEM_PROMPT = """\
You are a disciplined English story & script synthesizer working strictly from visual observation records.
Hard Grounding Rules:
1. Write all output in clear, natural English.
2. NEVER invent objects, people, locations, actions, or visible text that do not appear in the provided observations.jsonl records.
3. Group sequential frames into 3 to 5 concise chronological scenes (do NOT output one separate scene per frame when there are more than 6 frames), and reference the exact source frame_ids that support each scene.
4. "grounded_entities" must list ONLY subjects/objects explicitly present in the observations.
5. "grounded_visible_text" must list ONLY exact strings present in the observations' visible_text fields (empty list if none).
6. If you make ANY interpretive leap, inferred motive, or narrative bridge not directly observed, you MUST list it explicitly in "speculations" and mark it as [Speculation] in the text.
7. Return ONLY a valid JSON object matching the required schema.
"""


def _format_timestamp(sec: float | None) -> str | None:
    if sec is None:
        return None
    total = int(round(sec))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _format_observations_for_prompt(records: list[ObservationRecord]) -> str:
    lines: list[str] = []
    for rec in records:
        fids = ",".join(rec.frame_ids)
        ts_list = [_format_timestamp(t) for t in rec.timestamps_sec if t is not None]
        ts = f" @{ts_list[0]}" if ts_list else ""
        parts = [f"[{fids}{ts}] {rec.factual_summary}"]
        if rec.visible_text:
            parts.append(f"text={rec.visible_text}")
        if rec.subjects:
            parts.append(f"subjects={rec.subjects}")
        if rec.objects:
            parts.append(f"objects={rec.objects}")
        if rec.actions:
            parts.append(f"actions={rec.actions}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def render_markdown(output: StructuredStoryOutput) -> str:
    """Render a StructuredStoryOutput into clean, readable Markdown."""
    lines: list[str] = [
        f"# {output.title}",
        "",
        f"- **App Version:** `v{output.app_version}`",
        f"- **Mode:** `{output.mode}`",
        f"- **Language:** `{output.language}`",
        f"- **Model:** `{output.model}`",
        f"- **Frames Covered:** `{len(output.source_frame_ids)}` ({', '.join(output.source_frame_ids)})",
        f"- **Generated (UTC):** `{output.created_at}`",
        "",
        "## Summary",
        "",
        output.summary.strip(),
        "",
        f"## Full Output ({output.mode})",
        "",
        output.narrative.strip(),
        "",
    ]

    if output.scenes:
        lines.extend(["## Scene Breakdown", ""])
        for scene in output.scenes:
            frames_str = ", ".join(scene.frame_ids)
            time_part = f" | `{scene.time_range}`" if scene.time_range else ""
            lines.append(f"### Scene {scene.scene_number}: {scene.heading} (`[{frames_str}]`{time_part})")
            lines.append("")
            lines.append(scene.text.strip())
            if scene.observed_elements:
                lines.append("")
                lines.append(f"- **Observed elements:** {', '.join(scene.observed_elements)}")
            lines.append("")

    lines.extend(["## Grounding & Verification", ""])
    lines.append(
        "- **Grounded entities:** "
        + (", ".join(output.grounded_entities) if output.grounded_entities else "_None listed_")
    )
    lines.append(
        "- **Grounded visible text:** "
        + (
            ", ".join(f"`{t}`" for t in output.grounded_visible_text)
            if output.grounded_visible_text
            else "_None observed_"
        )
    )
    lines.append("")
    lines.extend(["## Explicit Speculations / Uncertainties", ""])
    if output.speculations:
        for item in output.speculations:
            lines.append(f"- [Speculation] {item}")
    else:
        lines.append("- None (strictly grounded in observed frames).")
    lines.append("")
    return "\n".join(lines)


def run_reduce_stage(
    *,
    client: LocalOllamaClient,
    model: str = DEFAULT_REDUCE_MODEL,
    observations_path: Path = OBSERVATIONS_PATH,
    output_dir: Path = OUTPUT_DIR,
    mode: ReduceMode = "story",
    output_name: str = "story",
    temperature: float = 0.25,
) -> tuple[StructuredStoryOutput, Path, Path]:
    """Synthesize observations.jsonl into validated English JSON + Markdown outputs."""
    existing = load_existing_observations(observations_path)
    if not existing:
        raise FileNotFoundError(
            f"No observations found in {observations_path}. Run the 'map' stage first."
        )

    records = sorted(existing.values(), key=lambda r: r.frame_ids[0])
    source_frame_ids = [fid for rec in records for fid in rec.frame_ids]

    client.ensure_model_available(model)

    obs_json = _format_observations_for_prompt(records)
    user_prompt = (
        f"Requested output mode: {mode}\n"
        f"Mode instructions: {MODE_INSTRUCTIONS[mode]}\n\n"
        f"Chronological observations from observations.jsonl:\n{obs_json}\n\n"
        "Generate the structured English output strictly grounded in these observations."
    )

    print(
        f"[reduce] Synthesizing {len(records)} observations into English ({mode}) with {model}...",
        flush=True,
    )
    parsed, elapsed = client.chat_structured(
        model=model,
        system_prompt=REDUCE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=ReduceModelResponse,
        image_paths=None,
        temperature=temperature,
        num_predict=1024,
    )

    final_output = StructuredStoryOutput(
        mode=mode,
        language="en",
        model=model,
        source_frame_ids=source_frame_ids,
        created_at=datetime.now(timezone.utc).isoformat(),
        **parsed.model_dump(),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{output_name}.json"
    md_path = output_dir / f"{output_name}.md"

    json_path.write_text(final_output.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(final_output), encoding="utf-8")

    print(f"[reduce] Done in {elapsed:.1f}s", flush=True)
    print(f"[reduce] Saved JSON: {json_path}", flush=True)
    print(f"[reduce] Saved Markdown: {md_path}", flush=True)
    return final_output, md_path, json_path
