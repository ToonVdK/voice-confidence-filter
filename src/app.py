"""Lightweight Gradio demo for side-by-side comparison of Conditions A-D."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import yaml

from src.pipeline import process_clip
from src.preprocess import prepare_clip


CONFIG_PATH = Path("configs/default.yaml")


def run_demo(audio_path: str, f0_shift_st: float, speed_factor: float, target_pause_s: float):
    if not audio_path:
        return None, None, None, None, "Please upload or record a WAV clip."

    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["prosody"]["f0_shift_semitones"] = float(f0_shift_st)
    cfg["prosody"]["speed_factor"] = float(speed_factor)
    cfg["fluency"]["target_pause_s"] = float(target_pause_s)

    clip_id = "demo_clip"
    prepare_clip(Path(audio_path), clip_id=clip_id, cfg=cfg)
    outs = process_clip(clip_id, cfg=cfg, skip_detect=False)

    return (
        str(outs["A_orig"]),
        str(outs["B_fluency"]),
        str(outs["C_prosody"]),
        str(outs["D_full"]),
        "Processed all 4 conditions (loudness-matched to -16 LUFS).",
    )


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Voice Confidence Filter") as demo:
        gr.Markdown("## Voice Confidence Filter — Ablation Demo (A–D)")
        with gr.Row():
            inp = gr.Audio(type="filepath", label="Input Speech (.wav)")
            with gr.Column():
                f0_slider = gr.Slider(-2.0, 0.5, value=-0.7, step=0.1, label="F0 Shift (semitones)")
                spd_slider = gr.Slider(1.0, 1.2, value=1.07, step=0.01, label="Speaking Rate Factor")
                pause_slider = gr.Slider(0.15, 0.50, value=0.30, step=0.05, label="Compressed Pause (s)")
                btn = gr.Button("Run Pipeline", variant="primary")
        status = gr.Textbox(label="Status", interactive=False)
        with gr.Row():
            out_a = gr.Audio(label="Condition A: Original (-16 LUFS)")
            out_b = gr.Audio(label="Condition B: Fluency Only")
        with gr.Row():
            out_c = gr.Audio(label="Condition C: Prosody Only")
            out_d = gr.Audio(label="Condition D: Full Filter")

        btn.click(
            run_demo,
            inputs=[inp, f0_slider, spd_slider, pause_slider],
            outputs=[out_a, out_b, out_c, out_d, status],
        )
    return demo


if __name__ == "__main__":
    build_ui().launch()
