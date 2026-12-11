"""Stage 3 (Person A): Temporal fluency editor.

Removes detected filled pauses (snapped to nearest waveform zero-crossings),
compresses excessive silent gaps to natural breathing pauses filled with ambient
room tone, and joins cut boundaries with raised-cosine (Hann) crossfades.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from src.preprocess import crossfade_concat


def snap_to_zero_crossing(audio: np.ndarray, idx: int, pad_samples: int) -> int:
    """Return sample index of the nearest zero-crossing within [idx-pad, idx+pad]."""
    n = len(audio)
    idx = int(np.clip(idx, 0, n - 1))
    lo = max(0, idx - pad_samples)
    hi = min(n - 1, idx + pad_samples)
    window = audio[lo : hi + 1]
    if len(window) < 2:
        return idx

    crossings = np.where(window[:-1] * window[1:] <= 0.0)[0]
    if len(crossings) == 0:
        return idx
    abs_crossings = lo + crossings
    best = abs_crossings[np.argmin(np.abs(abs_crossings - idx))]
    return int(best)


def tile_room_tone(room_tone: np.ndarray, target_samples: int, fade_samples: int) -> np.ndarray:
    """Tile a room-tone loop seamlessly to target_samples."""
    if target_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if len(room_tone) == 0:
        return np.zeros(target_samples, dtype=np.float32)
    if len(room_tone) >= target_samples:
        return room_tone[:target_samples].astype(np.float32)

    chunks = [room_tone]
    total = len(room_tone)
    while total < target_samples + fade_samples:
        chunks.append(room_tone)
        total += len(room_tone) - fade_samples
    return crossfade_concat(chunks, fade_samples=fade_samples)[:target_samples]


def edit_temporal_fluency(
    audio: np.ndarray,
    sr: int,
    annotation: dict,
    room_tone: np.ndarray,
    cfg: dict,
) -> np.ndarray:
    """Apply filler removal + pause compression with Hann crossfading."""
    flu_cfg = cfg["fluency"]
    target_pause_samples = int(round(float(flu_cfg.get("target_pause_s", 0.30)) * sr))
    fade_samples = max(16, int(round(float(flu_cfg.get("crossfade_ms", 20.0)) * sr / 1000.0)))
    zc_pad = int(round(float(flu_cfg.get("zero_crossing_pad_ms", 10.0)) * sr / 1000.0))
    filler_pad = int(round(float(flu_cfg.get("filler_pad_ms", 15.0)) * sr / 1000.0))

    n = len(audio)
    # Build unified edit operations: (start_sample, end_sample, replacement_samples)
    ops: list[tuple[int, int, int]] = []
    for f in annotation.get("fillers", []):
        s = max(0, int(round(float(f["start"]) * sr)) - filler_pad)
        e = min(n, int(round(float(f["end"]) * sr)) + filler_pad)
        if e > s:
            ops.append((s, e, 0))  # Delete filler

    for p in annotation.get("long_pauses", []):
        s = max(0, int(round(float(p["start"]) * sr)))
        e = min(n, int(round(float(p["end"]) * sr)))
        if e - s > target_pause_samples:
            ops.append((s, e, target_pause_samples))  # Compress pause

    if not ops:
        return audio.astype(np.float32)

    # Sort and merge overlapping edits (if a pause and filler overlap, preserve pause target)
    ops.sort(key=lambda x: x[0])
    merged: list[tuple[int, int, int]] = []
    for s, e, rep in ops:
        if merged and s <= merged[-1][1]:
            ps, pe, prep = merged[-1]
            merged[-1] = (ps, max(pe, e), max(prep, rep))
        else:
            merged.append((s, e, rep))

    segments: list[np.ndarray] = []
    cursor = 0
    for s, e, rep_len in merged:
        cut_start = snap_to_zero_crossing(audio, s, zc_pad)
        cut_end = snap_to_zero_crossing(audio, e, zc_pad)

        if cut_start > cursor:
            segments.append(audio[cursor:cut_start])

        if rep_len > 0:
            rt = tile_room_tone(room_tone, rep_len + fade_samples, fade_samples=fade_samples // 2)
            segments.append(rt)

        cursor = max(cursor, cut_end)

    if cursor < n:
        segments.append(audio[cursor:])

    if not segments:
        return audio.astype(np.float32)

    return crossfade_concat(segments, fade_samples=fade_samples).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Temporal fluency editing")
    parser.add_argument("--clip", type=str, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    audio, sr = sf.read(str(Path("data/raw_24k") / f"{args.clip}.wav"), dtype="float32")
    rt_path = Path("data/room_tone") / f"{args.clip}.wav"
    room_tone = sf.read(str(rt_path), dtype="float32")[0] if rt_path.exists() else np.zeros(sr, dtype=np.float32)
    with (Path("data/annotations") / f"{args.clip}.json").open("r", encoding="utf-8") as f:
        annotation = json.load(f)

    edited = edit_temporal_fluency(audio, sr, annotation, room_tone, cfg)
    out_path = args.out or (Path("outputs/B_fluency") / f"{args.clip}.wav")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), edited, sr)
    print(f"[ok] {args.clip}: {len(audio)/sr:.2f}s -> {len(edited)/sr:.2f}s ({out_path})")


if __name__ == "__main__":
    main()
