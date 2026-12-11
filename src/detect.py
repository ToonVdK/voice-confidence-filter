"""Stage 2 (Person A): Verbatim filler & long-pause detection.

Outputs a standardized JSON file per clip to data/annotations/<clip_id>.json
so Stage 3 (fluency editing) and Stage 4 (prosody shaping) share one clean contract.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import soundfile as sf
import torch
import yaml


def _clean_token(tok: str) -> str:
    return re.sub(r"[^a-zA-Z\[\]\*]", "", tok).strip().lower()


def detect_speech_and_pauses_silero(
    wav_16k_path: Path,
    min_pause_s: float = 0.65,
    vad_threshold: float = 0.5,
) -> tuple[list[dict], list[dict], float]:
    """Run Silero VAD on 16 kHz audio to extract speech segments and long pauses."""
    from silero_vad import get_speech_timestamps, load_silero_vad, read_audio

    sr = 16000
    wav = read_audio(str(wav_16k_path), sampling_rate=sr)
    duration_s = float(len(wav)) / sr

    model = load_silero_vad()
    timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=sr,
        threshold=vad_threshold,
        return_seconds=True,
    )

    speech_segments = [
        {"start": round(float(seg["start"]), 3), "end": round(float(seg["end"]), 3)}
        for seg in timestamps
    ]

    long_pauses: list[dict] = []
    for prev, curr in zip(speech_segments, speech_segments[1:]):
        gap = curr["start"] - prev["end"]
        if gap >= min_pause_s:
            long_pauses.append(
                {
                    "start": round(prev["end"], 3),
                    "end": round(curr["start"], 3),
                    "duration": round(gap, 3),
                }
            )

    return speech_segments, long_pauses, duration_s


def detect_fillers_crisperwhisper(
    wav_16k_path: Path,
    model_size: str,
    language: str,
    filler_tokens: set[str],
) -> tuple[list[dict], str]:
    """Run CrisperWhisper in verbatim mode and extract timestamped filler words."""
    from crisperwhisper import CrisperWhisperModel

    model = CrisperWhisperModel(model_size)
    result = model.transcribe(str(wav_16k_path), language=language, mode="verbatim")

    # Handle both object-style and dict-style return payloads across versions
    transcript = getattr(result, "text", None) or (
        result.get("text", "") if isinstance(result, dict) else ""
    )
    chunks = getattr(result, "words", None) or getattr(result, "chunks", None)
    if chunks is None and isinstance(result, dict):
        chunks = result.get("words") or result.get("chunks") or []
        if not chunks and "segments" in result:
            chunks = [w for seg in result["segments"] for w in seg.get("words", [])]

    fillers: list[dict] = []
    for item in chunks or []:
        if isinstance(item, dict):
            word = str(item.get("word") or item.get("text") or "").strip()
            ts = item.get("timestamp")
            start = item.get("start") if ts is None else ts[0]
            end = item.get("end") if ts is None else ts[1]
            conf = float(item.get("probability", item.get("confidence", 1.0)))
        else:
            word = str(getattr(item, "word", getattr(item, "text", ""))).strip()
            start = getattr(item, "start", None)
            end = getattr(item, "end", None)
            conf = float(getattr(item, "probability", getattr(item, "confidence", 1.0)))

        if start is None or end is None:
            continue
        cleaned = _clean_token(word)
        if cleaned in filler_tokens or word.upper() in {"[UH]", "[UM]"}:
            fillers.append(
                {
                    "token": word,
                    "start": round(float(start), 3),
                    "end": round(float(end), 3),
                    "confidence": round(conf, 3),
                }
            )
    return fillers, transcript.strip()


def detect_fillers_whisper_timestamped(
    wav_16k_path: Path,
    model_size: str,
    language: str,
    filler_tokens: set[str],
) -> tuple[list[dict], str]:
    """Fallback backend using whisper-timestamped (detect_disfluencies=True)."""
    import whisper_timestamped as whisper

    device = "cuda" if torch.cuda.is_available() else "cpu"
    audio = whisper.load_audio(str(wav_16k_path))
    model = whisper.load_model(model_size, device=device)
    result = whisper.transcribe(
        model, audio, language=language, detect_disfluencies=True
    )

    fillers: list[dict] = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            token = str(w.get("text", "")).strip()
            cleaned = _clean_token(token)
            if token == "[*]" or cleaned in filler_tokens:
                fillers.append(
                    {
                        "token": token,
                        "start": round(float(w["start"]), 3),
                        "end": round(float(w["end"]), 3),
                        "confidence": round(float(w.get("confidence", 1.0)), 3),
                    }
                )
    return fillers, str(result.get("text", "")).strip()


def run_detection(
    wav_16k_path: Path,
    clip_id: str,
    cfg: dict,
    out_json_path: Path | None = None,
) -> dict:
    det_cfg = cfg["detection"]
    backend = det_cfg.get("backend", "crisperwhisper")
    model_size = det_cfg.get("model_size", "turbo")
    language = det_cfg.get("language", "en")
    min_pause_s = float(det_cfg.get("min_pause_s", 0.65))
    vad_threshold = float(det_cfg.get("vad_threshold", 0.5))
    filler_tokens = {_clean_token(t) for t in det_cfg.get("filler_tokens", [])}

    speech_segments, long_pauses, duration_s = detect_speech_and_pauses_silero(
        wav_16k_path, min_pause_s=min_pause_s, vad_threshold=vad_threshold
    )

    if backend == "crisperwhisper":
        fillers, transcript = detect_fillers_crisperwhisper(
            wav_16k_path, model_size=model_size, language=language, filler_tokens=filler_tokens
        )
    elif backend == "whisper_timestamped":
        fillers, transcript = detect_fillers_whisper_timestamped(
            wav_16k_path, model_size=model_size, language=language, filler_tokens=filler_tokens
        )
    else:
        raise ValueError(f"Unknown detection backend: {backend}")

    info = sf.info(str(wav_16k_path))
    annotation = {
        "clip_id": clip_id,
        "duration_s": round(duration_s or info.duration, 3),
        "backend": backend,
        "transcript": transcript,
        "fillers": fillers,
        "long_pauses": long_pauses,
        "speech_segments": speech_segments,
    }

    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        with out_json_path.open("w", encoding="utf-8") as f:
            json.dump(annotation, f, indent=2)

    return annotation


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Detect fillers & long pauses")
    parser.add_argument("--clip", type=str, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    wav_16k = Path("data/raw_16k") / f"{args.clip}.wav"
    out_json = Path("data/annotations") / f"{args.clip}.json"
    ann = run_detection(wav_16k, args.clip, cfg, out_json_path=out_json)
    print(
        f"[ok] {args.clip}: {len(ann['fillers'])} fillers, "
        f"{len(ann['long_pauses'])} long pauses -> {out_json}"
    )


if __name__ == "__main__":
    main()
