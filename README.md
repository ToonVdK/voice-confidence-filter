# Voice Confidence Filter ("Auto-Tune" for Public Speaking)

An identity-preserving speech post-processor that transforms hesitant speech into confident, fluent delivery **without TTS re-synthesis**, built for Prof. Shinnosuke Takamichi's *Speech and Audio Processing* course.

## Research Question
> Which acoustic intervention—**temporal fluency editing** or **prosodic shaping**—contributes most to perceived vocal confidence, and where is the trade-off with audio naturalness?

## Pipeline & Ablation Conditions
1. **Stage 1 (`src/preprocess.py`):** 24 kHz (DSP) & 16 kHz (ASR) mono conversion + 1 s ambient room-tone capture.
2. **Stage 2 (`src/detect.py` — Person A):** Verbatim filler detection (`CrisperWhisper` / `whisper-timestamped`) + long-pause detection (`Silero VAD`) -> `data/annotations/<clip_id>.json`.
3. **Stage 3 (`src/fluency_edit.py` — Person A):** Zero-crossing filler removal, pause compression to 0.25–0.35 s, room-tone fill, and Hann crossfading.
4. **Stage 4 (`src/prosody_shape.py` — Person B):** Praat (`parselmouth`) TD-PSOLA pitch/rate shaping, phrase-final uptalk dampening, gentle RMS leveling, and `-16 LUFS` loudness normalization.

Running `src/pipeline.py` outputs four loudness-matched conditions per clip:
- `outputs/A_orig/` — Original speech (loudness-matched to `-16 LUFS`)
- `outputs/B_fluency/` — Temporal fluency editing only
- `outputs/C_prosody/` — Prosody & dynamics shaping only
- `outputs/D_full/` — Full pipeline (Fluency + Prosody)

---

## Quick Setup (Windows + RTX 4050/4070)

### 1. System Prerequisites
```powershell
winget install Gyan.FFmpeg
```
*(Restart your terminal so `ffmpeg` is on `PATH`. If `parselmouth` fails to import on Windows, install the Microsoft Visual C++ Redistributable x64.)*

### 2. Python Environment (Python 3.11 recommended)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel

# Install PyTorch with CUDA first
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install project dependencies
pip install -r requirements.txt
```

### 3. Hugging Face Login (for CrisperWhisper weights)
Accept any gated model terms on Hugging Face (`nyralabs/*`), then run:
```powershell
huggingface-cli login
```

---

## Usage

### 1. Add Clips & Fetch Audio Locally
Add YouTube segments to `data/clips.csv` (audio files are `.gitignore`d and **never redistributed**):
```csv
clip_id,youtube_url,start_s,end_s,speaker_gender,f0_min_hz,f0_max_hz,notes
clip_01,https://www.youtube.com/watch?v=EXAMPLE,65,88,M,75,300,Student pitch with fillers
```

Download and prepare 24 kHz + 16 kHz mono WAVs:
```powershell
python -m src.fetch_data
```

### 2. Run the Full Ablation Pipeline
```powershell
# Single clip
python -m src.pipeline --clip clip_01

# All clips in data/raw_24k/
python -m src.pipeline --all
```

### 3. Compute Objective Metrics (+ UTMOS)
```powershell
python -m src.eval_objective --utmos --out outputs/metrics.csv
```

### 4. Launch Optional Gradio Demo
```powershell
python -m src.app
```

---

## Data Policy
Per course guidelines, YouTube audio is used strictly for local academic experimentation and is **never committed or redistributed**. Only `data/clips.csv` (timestamps/metadata) and `data/annotations/*.json` are tracked in Git.
