"""Unified CLI pipeline generating all four ablation conditions (A, B, C, D).

Conditions (all loudness-matched to target_lufs for fair listening tests):
  - A_orig:    Original speech (loudness-matched only)
  - B_fluency: Stage 3 temporal fluency editing only
  - C_prosody: Stage 4 prosody & dynamics shaping only
  - D_full:    Stage 3 + Stage 4 combined
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import soundfile as sf
import yaml

from src.detect import run_detection
from src.fluency_edit import edit_temporal_fluency
from src.preprocess import extract_room_tone
from src.prosody_shape import normalize_lufs, shape_prosody


def load_clip_metadata(manifest: Path) -> dict[str, dict]:
    if not manifest.exists():
        return {}
    with manifest.open("r", encoding="utf-8", newline="") as f:
        return {row["clip_id"].strip(): row for row in csv.DictReader(f) if row.get("clip_id")}


def process_clip(
    clip_id: str,
    cfg: dict,
    meta: dict | None = None,
    skip_detect: bool = False,
) -> dict[str, Path]:
    raw_24k_path = Path("data/raw_24k") / f"{clip_id}.wav"
    raw_16k_path = Path("data/raw_16k") / f"{clip_id}.wav"
    rt_path = Path("data/room_tone") / f"{clip_id}.wav"
    ann_path = Path("data/annotations") / f"{clip_id}.json"

    if not raw_24k_path.exists():
        raise FileNotFoundError(f"Missing {raw_24k_path}. Run src.fetch_data or src.preprocess first.")

    audio, sr = sf.read(str(raw_24k_path), dtype="float32")
    target_lufs = float(cfg["audio"].get("target_lufs", -16.0))

    # Stage 1: Room tone
    if rt_path.exists():
        room_tone, _ = sf.read(str(rt_path), dtype="float32")
    else:
        room_tone = extract_room_tone(
            audio, sr=sr, duration_s=float(cfg["audio"].get("room_tone_duration_s", 1.0))
        )
        rt_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(rt_path), room_tone, sr)

    # Stage 2: Disfluency & pause detection
    if skip_detect and ann_path.exists():
        annotation = json.loads(ann_path.read_text(encoding="utf-8"))
    else:
        annotation = run_detection(raw_16k_path, clip_id, cfg, out_json_path=ann_path)

    f0_min = float(meta["f0_min_hz"]) if meta and meta.get("f0_min_hz") else None
    f0_max = float(meta["f0_max_hz"]) if meta and meta.get("f0_max_hz") else None

    # Condition A: Original (loudness-matched)
    cond_a = normalize_lufs(audio, sr=sr, target_lufs=target_lufs)

    # Condition B: Fluency-only (loudness-matched)
    cond_b_raw = edit_temporal_fluency(audio, sr=sr, annotation=annotation, room_tone=room_tone, cfg=cfg)
    cond_b = normalize_lufs(cond_b_raw, sr=sr, target_lufs=target_lufs)

    # Condition C: Prosody-only
    cond_c = shape_prosody(
        audio, sr=sr, cfg=cfg, annotation=annotation, f0_min_override=f0_min, f0_max_override=f0_max
    )

    # Condition D: Full Filter (Fluency -> Prosody; omit pre-edit timestamps for uptalk since timeline shifted)
    cond_d = shape_prosody(
        cond_b_raw, sr=sr, cfg=cfg, annotation=None, f0_min_override=f0_min, f0_max_override=f0_max
    )

    out_map = {
        "A_orig": Path("outputs/A_orig") / f"{clip_id}.wav",
        "B_fluency": Path("outputs/B_fluency") / f"{clip_id}.wav",
        "C_prosody": Path("outputs/C_prosody") / f"{clip_id}.wav",
        "D_full": Path("outputs/D_full") / f"{clip_id}.wav",
    }
    signals = {
        "A_orig": cond_a,
        "B_fluency": cond_b,
        "C_prosody": cond_c,
        "D_full": cond_d,
    }

    for cond, path in out_map.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), signals[cond], sr)

    print(
        f"[done] {clip_id} | orig={len(cond_a)/sr:.2f}s | B={len(cond_b)/sr:.2f}s "
        f"| C={len(cond_c)/sr:.2f}s | D={len(cond_d)/sr:.2f}s"
    )
    return out_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Voice Confidence Filter pipeline (A-D)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--clip", type=str, help="Single clip_id to process")
    group.add_argument("--all", action="store_true", help="Process all WAVs in data/raw_24k/")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("data/clips.csv"))
    parser.add_argument(
        "--skip-detect",
        action="store_true",
        help="Reuse existing data/annotations/<clip_id>.json if present",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    meta_map = load_clip_metadata(args.manifest)
    if args.clip:
        clip_ids = [args.clip]
    else:
        clip_ids = sorted(p.stem for p in Path("data/raw_24k").glob("*.wav"))

    if not clip_ids:
        print("No WAV files found in data/raw_24k/.")
        return

    for cid in clip_ids:
        process_clip(cid, cfg, meta=meta_map.get(cid), skip_detect=args.skip_detect)


if __name__ == "__main__":
    main()
