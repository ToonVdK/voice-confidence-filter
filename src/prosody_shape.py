"""Stage 4 (Person B): Prosodic enhancement & loudness stabilization.

Uses Praat (Parselmouth) TD-PSOLA for identity-preserving pitch/rate manipulation,
optional phrase-final uptalk dampening, gentle RMS dynamic compression to keep
trailing phrase endings audible, and pyloudnorm loudness normalization (-16 LUFS).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call
import pyloudnorm as pyln
import soundfile as sf
import yaml


def normalize_lufs(audio: np.ndarray, sr: int, target_lufs: float = -16.0) -> np.ndarray:
    """Normalize audio to target integrated LUFS with safe -1 dBFS peak ceiling."""
    audio = np.asarray(audio, dtype=np.float64)
    if len(audio) < int(0.4 * sr) or np.max(np.abs(audio)) < 1e-7:
        return audio.astype(np.float32)

    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio)
    if np.isfinite(loudness):
        audio = pyln.normalize.loudness(audio, loudness, target_lufs)

    peak = np.max(np.abs(audio))
    ceiling = 0.891  # -1 dBFS
    if peak > ceiling:
        audio = audio * (ceiling / peak)
    return audio.astype(np.float32)


def compress_dynamics(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -22.0,
    ratio: float = 2.0,
    attack_ms: float = 15.0,
    release_ms: float = 150.0,
) -> np.ndarray:
    """Gentle feed-forward RMS envelope compressor to stabilize trailing volume."""
    x = np.asarray(audio, dtype=np.float64)
    eps = 1e-8
    attack_coeff = np.exp(-1.0 / max(1.0, sr * attack_ms / 1000.0))
    release_coeff = np.exp(-1.0 / max(1.0, sr * release_ms / 1000.0))

    env = np.zeros_like(x)
    level = 0.0
    abs_x = np.abs(x)
    for i in range(len(x)):
        cur = abs_x[i]
        coeff = attack_coeff if cur > level else release_coeff
        level = coeff * level + (1.0 - coeff) * cur
        env[i] = level

    env_db = 20.0 * np.log10(env + eps)
    over_db = np.maximum(0.0, env_db - threshold_db)
    gain_reduction_db = over_db * (1.0 - 1.0 / max(1.0, ratio))
    gain = 10.0 ** (-gain_reduction_db / 20.0)
    return (x * gain).astype(np.float32)


def _damp_phrase_final_uptalk(
    pitch_tier,
    speech_segments: list[dict],
    window_s: float = 0.35,
    slope_thresh_st: float = 1.5,
) -> None:
    """Gently flatten rising pitch contours right before phrase boundaries."""
    num_pts = call(pitch_tier, "Get number of points")
    if num_pts < 4:
        return

    times = np.array([call(pitch_tier, "Get time from index", i) for i in range(1, num_pts + 1)])
    freqs = np.array([call(pitch_tier, "Get value at index", i) for i in range(1, num_pts + 1)])

    for seg in speech_segments:
        seg_end = float(seg["end"])
        seg_start = max(float(seg["start"]), seg_end - window_s)
        mask = (times >= seg_start) & (times <= seg_end)
        idxs = np.where(mask)[0]
        if len(idxs) < 4:
            continue

        seg_f = freqs[idxs]
        mid = len(seg_f) // 2
        f_early = np.median(seg_f[:mid])
        f_late = np.median(seg_f[mid:])
        if f_early <= 0 or f_late <= 0:
            continue

        rise_st = 12.0 * np.log2(f_late / f_early)
        if rise_st >= slope_thresh_st:
            # Blend final points downward toward a level/slightly falling contour
            t_norm = np.linspace(0.0, 1.0, len(idxs))
            target_contour = f_early * (2.0 ** (-0.5 * t_norm / 12.0))
            for k, pt_idx in enumerate(idxs):
                blended = float(0.35 * freqs[pt_idx] + 0.65 * target_contour[k])
                t_val = float(times[pt_idx])
                call(pitch_tier, "Remove point", int(pt_idx + 1))
                call(pitch_tier, "Add point", t_val, blended)
                freqs[pt_idx] = blended


def shape_prosody(
    audio: np.ndarray,
    sr: int,
    cfg: dict,
    annotation: dict | None = None,
    f0_min_override: float | None = None,
    f0_max_override: float | None = None,
) -> np.ndarray:
    """Apply TD-PSOLA pitch/rate shaping + RMS compression + LUFS normalization."""
    p_cfg = cfg["prosody"]
    target_lufs = float(cfg["audio"].get("target_lufs", -16.0))

    f0_min = float(f0_min_override or p_cfg.get("f0_min_hz", 75.0))
    f0_max = float(f0_max_override or p_cfg.get("f0_max_hz", 400.0))
    shift_st = float(p_cfg.get("f0_shift_semitones", -0.7))
    speed_factor = float(p_cfg.get("speed_factor", 1.07))

    sound = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=sr)
    manipulation = call(sound, "To Manipulation", 0.01, f0_min, f0_max)

    # 1. Pitch contour adjustment
    pitch_tier = call(manipulation, "Extract pitch tier")
    if abs(shift_st) > 1e-4:
        factor = 2.0 ** (shift_st / 12.0)
        call(pitch_tier, "Multiply frequencies", sound.xmin, sound.xmax, factor)

    if p_cfg.get("damp_uptalk", True) and annotation and annotation.get("speech_segments"):
        _damp_phrase_final_uptalk(
            pitch_tier,
            annotation["speech_segments"],
            window_s=float(p_cfg.get("uptalk_window_s", 0.35)),
            slope_thresh_st=float(p_cfg.get("uptalk_slope_thresh_st", 1.5)),
        )
    call([pitch_tier, manipulation], "Replace pitch tier")

    # 2. Mild speaking-rate normalization (Praat duration factor < 1.0 speeds up)
    if abs(speed_factor - 1.0) > 1e-4:
        dur_tier = call(manipulation, "Extract duration tier")
        dur_factor = 1.0 / speed_factor
        call(dur_tier, "Add point", (sound.xmin + sound.xmax) / 2.0, dur_factor)
        call([dur_tier, manipulation], "Replace duration tier")

    shaped_sound = call(manipulation, "Get resynthesis (overlap-add)")
    y = shaped_sound.values[0].astype(np.float32)

    # 3. Gentle dynamic range compression + LUFS loudness normalization
    y = compress_dynamics(
        y,
        sr=sr,
        threshold_db=float(p_cfg.get("comp_threshold_db", -22.0)),
        ratio=float(p_cfg.get("comp_ratio", 2.0)),
        attack_ms=float(p_cfg.get("comp_attack_ms", 15.0)),
        release_ms=float(p_cfg.get("comp_release_ms", 150.0)),
    )
    y = normalize_lufs(y, sr=sr, target_lufs=target_lufs)
    return y


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Prosody & loudness shaping")
    parser.add_argument("--clip", type=str, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    audio, sr = sf.read(str(Path("data/raw_24k") / f"{args.clip}.wav"), dtype="float32")
    ann_path = Path("data/annotations") / f"{args.clip}.json"
    annotation = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.exists() else None

    shaped = shape_prosody(audio, sr, cfg, annotation=annotation)
    out_path = args.out or (Path("outputs/C_prosody") / f"{args.clip}.wav")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), shaped, sr)
    print(f"[ok] {args.clip} -> {out_path}")


if __name__ == "__main__":
    main()
