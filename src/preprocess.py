"""Stage 1: Preprocessing & ambient room-tone extraction."""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import yaml


def crossfade_concat(chunks: list[np.ndarray], fade_samples: int) -> np.ndarray:
    """Concatenate short audio chunks smoothly with Hann crossfades."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    out = chunks[0].astype(np.float32)
    for nxt in chunks[1:]:
        nxt = nxt.astype(np.float32)
        f_len = min(fade_samples, len(out) // 2, len(nxt) // 2)
        if f_len <= 1:
            out = np.concatenate([out, nxt])
            continue
        t = np.linspace(0.0, 1.0, f_len, dtype=np.float32)
        fade_out = 0.5 * (1.0 + np.cos(np.pi * t))
        fade_in = 0.5 * (1.0 - np.cos(np.pi * t))
        overlap = out[-f_len:] * fade_out + nxt[:f_len] * fade_in
        out = np.concatenate([out[:-f_len], overlap, nxt[f_len:]])
    return out


def extract_room_tone(
    audio: np.ndarray,
    sr: int,
    duration_s: float = 1.0,
    frame_ms: float = 50.0,
    top_quiet_pct: float = 15.0,
) -> np.ndarray:
    """Extract a smooth ambient room-tone loop from the quietest non-zero frames.

    Avoids digital-zero frames (pure silence) so edited pauses match the recording's
    natural background noise floor.
    """
    target_samples = int(round(duration_s * sr))
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = frame_len // 2

    if len(audio) < frame_len:
        return np.zeros(target_samples, dtype=np.float32)

    frames = librosa.util.frame(audio, frame_length=frame_len, hop_length=hop_len).T
    rms = np.sqrt(np.mean(frames**2, axis=1))

    # Ignore near-digital-zero frames if possible
    non_zero = np.where(rms > 1e-6)[0]
    candidate_idx = non_zero if len(non_zero) >= 4 else np.arange(len(rms))
    candidate_rms = rms[candidate_idx]

    cutoff = np.percentile(candidate_rms, top_quiet_pct)
    quiet_idx = candidate_idx[candidate_rms <= cutoff]
    if len(quiet_idx) == 0:
        quiet_idx = candidate_idx[np.argsort(candidate_rms)[:4]]

    fade_samples = max(16, int(round(sr * 0.01)))
    collected: list[np.ndarray] = []
    total_len = 0
    ptr = 0
    while total_len < target_samples + fade_samples * 2:
        chunk = frames[quiet_idx[ptr % len(quiet_idx)]]
        collected.append(chunk)
        total_len += len(chunk) - fade_samples
        ptr += 1

    loop = crossfade_concat(collected, fade_samples=fade_samples)
    return loop[:target_samples].astype(np.float32)


def prepare_clip(
    input_wav: Path,
    clip_id: str,
    cfg: dict,
    raw_24k_dir: Path = Path("data/raw_24k"),
    raw_16k_dir: Path = Path("data/raw_16k"),
    room_tone_dir: Path = Path("data/room_tone"),
) -> dict[str, Path]:
    dsp_sr = int(cfg["audio"]["dsp_sr"])
    asr_sr = int(cfg["audio"]["asr_sr"])
    rt_dur = float(cfg["audio"].get("room_tone_duration_s", 1.0))

    raw_24k_dir.mkdir(parents=True, exist_ok=True)
    raw_16k_dir.mkdir(parents=True, exist_ok=True)
    room_tone_dir.mkdir(parents=True, exist_ok=True)

    y_24k, _ = librosa.load(str(input_wav), sr=dsp_sr, mono=True)
    y_16k = librosa.resample(y_24k, orig_sr=dsp_sr, target_sr=asr_sr)
    room_tone = extract_room_tone(y_24k, sr=dsp_sr, duration_s=rt_dur)

    p_24k = raw_24k_dir / f"{clip_id}.wav"
    p_16k = raw_16k_dir / f"{clip_id}.wav"
    p_rt = room_tone_dir / f"{clip_id}.wav"

    sf.write(str(p_24k), y_24k, dsp_sr)
    sf.write(str(p_16k), y_16k, asr_sr)
    sf.write(str(p_rt), room_tone, dsp_sr)

    return {"wav_24k": p_24k, "wav_16k": p_16k, "room_tone": p_rt}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Extract mono WAVs & room tone")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--clip-id", type=str, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = prepare_clip(args.input, args.clip_id, cfg)
    for k, v in paths.items():
        print(f"[ok] {k}: {v}")


if __name__ == "__main__":
    main()
