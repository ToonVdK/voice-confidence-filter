"""Objective acoustic & speech-quality evaluation across Conditions A-D.

Computes per-clip duration, pause ratio, mean F0, F0 std, integrated LUFS,
and optionally predicted MOS via UTMOS (tarepan/SpeechMOS).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import parselmouth
import pyloudnorm as pyln
import soundfile as sf
import torch


CONDITIONS = ("A_orig", "B_fluency", "C_prosody", "D_full")


def compute_acoustic_metrics(wav_path: Path, f0_min: float = 75.0, f0_max: float = 400.0) -> dict:
    y, sr = sf.read(str(wav_path), dtype="float32")
    duration_s = len(y) / sr

    # Pitch stats via Praat
    sound = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    pitch = sound.to_pitch(pitch_floor=f0_min, pitch_ceiling=f0_max)
    f0_vals = pitch.selected_array["frequency"]
    voiced = f0_vals[f0_vals > 0]
    f0_mean = float(np.mean(voiced)) if len(voiced) else np.nan
    f0_std = float(np.std(voiced)) if len(voiced) else np.nan

    # Pause ratio via energy threshold relative to clip peak
    non_silent = librosa.effects.split(y, top_db=30)
    speech_samples = sum(e - s for s, e in non_silent)
    pause_ratio = max(0.0, 1.0 - (speech_samples / max(1, len(y))))

    # Integrated loudness & dynamic range proxy (95th - 10th percentile frame dB)
    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(y.astype(np.float64)))
    rms = librosa.feature.rms(y=y)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-8)
    voiced_db = rms_db[rms_db > np.percentile(rms_db, 20)]
    dyn_range_db = float(np.percentile(voiced_db, 95) - np.percentile(voiced_db, 10)) if len(voiced_db) else np.nan

    return {
        "duration_s": round(duration_s, 3),
        "pause_ratio": round(pause_ratio, 4),
        "f0_mean_hz": round(f0_mean, 2) if np.isfinite(f0_mean) else np.nan,
        "f0_std_hz": round(f0_std, 2) if np.isfinite(f0_std) else np.nan,
        "lufs": round(lufs, 2) if np.isfinite(lufs) else np.nan,
        "dyn_range_db": round(dyn_range_db, 2) if np.isfinite(dyn_range_db) else np.nan,
    }


def load_utmos_predictor():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = torch.hub.load(
        "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
    ).to(device)
    predictor.eval()
    return predictor, device


def score_utmos(wav_path: Path, predictor, device: str) -> float:
    y, sr = librosa.load(str(wav_path), sr=16000, mono=True)
    tensor = torch.from_numpy(y).unsqueeze(0).to(device)
    with torch.no_grad():
        score = predictor(tensor, sr)
    return round(float(score.item()), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Conditions A-D objectively")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--utmos", action="store_true", help="Compute UTMOS scores via torch.hub")
    parser.add_argument("--out", type=Path, default=Path("outputs/metrics.csv"))
    args = parser.parse_args()

    predictor, device = load_utmos_predictor() if args.utmos else (None, "cpu")
    rows = []

    for cond in CONDITIONS:
        cond_dir = args.outputs_dir / cond
        if not cond_dir.exists():
            continue
        for wav_path in sorted(cond_dir.glob("*.wav")):
            metrics = compute_acoustic_metrics(wav_path)
            if predictor is not None:
                metrics["utmos"] = score_utmos(wav_path, predictor, device)
            rows.append({"clip_id": wav_path.stem, "condition": cond, **metrics})

    if not rows:
        print(f"No output WAVs found under {args.outputs_dir}/(A_orig|B_fluency|C_prosody|D_full).")
        return

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"[ok] Saved {len(df)} rows -> {args.out}\n")
    print(df.groupby("condition").mean(numeric_only=True).round(3))


if __name__ == "__main__":
    main()
