"""Download YouTube speech clips listed in data/clips.csv into local WAV folders.

Audio files are stored in gitignored directories (data/raw_24k/, data/raw_16k/)
and must never be redistributed.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml


def format_timestamp(seconds: float) -> str:
    total = float(seconds)
    hrs = int(total // 3600)
    mins = int((total % 3600) // 60)
    secs = total % 60
    return f"{hrs:02d}:{mins:02d}:{secs:06.3f}"


def check_dependencies() -> None:
    for binary in ("yt-dlp", "ffmpeg"):
        if shutil.which(binary) is None:
            raise RuntimeError(
                f"Required command '{binary}' not found on PATH. "
                "Install ffmpeg (winget install Gyan.FFmpeg) and yt-dlp (pip install yt-dlp)."
            )


def fetch_clip(
    clip_id: str,
    youtube_url: str,
    start_s: float,
    end_s: float,
    raw_24k_dir: Path,
    raw_16k_dir: Path,
    dsp_sr: int = 24000,
    asr_sr: int = 16000,
    force: bool = False,
) -> tuple[Path, Path]:
    out_24k = raw_24k_dir / f"{clip_id}.wav"
    out_16k = raw_16k_dir / f"{clip_id}.wav"
    if not force and out_24k.exists() and out_16k.exists():
        print(f"[skip] {clip_id} already exists.")
        return out_24k, out_16k

    section = f"*{format_timestamp(start_s)}-{format_timestamp(end_s)}"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_template = str(Path(tmpdir) / f"{clip_id}.%(ext)s")
        yt_cmd = [
            "yt-dlp",
            "-x",
            "--audio-format",
            "wav",
            "--download-sections",
            section,
            "--force-keyframes-at-cuts",
            "-o",
            tmp_template,
            youtube_url,
        ]
        print(f"[download] {clip_id} ({section}) <- {youtube_url}")
        subprocess.run(yt_cmd, check=True)

        downloaded = list(Path(tmpdir).glob(f"{clip_id}.*"))
        if not downloaded:
            raise FileNotFoundError(f"yt-dlp produced no audio file for {clip_id}")
        src_audio = downloaded[0]

        raw_24k_dir.mkdir(parents=True, exist_ok=True)
        raw_16k_dir.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src_audio), "-ac", "1", "-ar", str(dsp_sr), str(out_24k)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(out_24k), "-ac", "1", "-ar", str(asr_sr), str(out_16k)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"[ok] {clip_id} -> {out_24k} & {out_16k}")
    return out_24k, out_16k


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch clips from data/clips.csv")
    parser.add_argument("--manifest", type=Path, default=Path("data/clips.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--clip", type=str, default=None, help="Fetch only this clip_id")
    parser.add_argument("--force", action="store_true", help="Re-download existing clips")
    args = parser.parse_args()

    check_dependencies()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dsp_sr = int(cfg["audio"]["dsp_sr"])
    asr_sr = int(cfg["audio"]["asr_sr"])
    raw_24k_dir = Path("data/raw_24k")
    raw_16k_dir = Path("data/raw_16k")

    with args.manifest.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print(f"No rows found in {args.manifest}. Add YouTube clips first.")
        return

    for row in rows:
        clip_id = row["clip_id"].strip()
        if not clip_id or (args.clip and clip_id != args.clip):
            continue
        fetch_clip(
            clip_id=clip_id,
            youtube_url=row["youtube_url"].strip(),
            start_s=float(row["start_s"]),
            end_s=float(row["end_s"]),
            raw_24k_dir=raw_24k_dir,
            raw_16k_dir=raw_16k_dir,
            dsp_sr=dsp_sr,
            asr_sr=asr_sr,
            force=args.force,
        )


if __name__ == "__main__":
    main()
