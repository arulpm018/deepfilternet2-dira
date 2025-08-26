import argparse
import os
import sys
import tempfile
from typing import Optional

import torch

from df import config
from df.enhance import enhance, init_df, load_audio, save_audio
from df.io import resample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Denoise audio with DeepFilterNet2 (no GUI)")
    parser.add_argument("input", help="Path to input WAV/FLAC/MP3 file")
    parser.add_argument("--output-dir", default="./outputs", help="Directory to save outputs")
    parser.add_argument("--sr", type=int, default=None, help="Target sample rate (default: df.sr)")
    parser.add_argument("--max-seconds", type=int, default=10, help="Trim input to N seconds (default: 10)")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"], help="Force device (default: auto)")
    return parser.parse_args()


def select_device(force: Optional[str] = None) -> torch.device:
    # Prefer CPU by default to avoid MPS/NumPy interop issues in df.enhance
    if force == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if force == "mps":
        # MPS path is not supported due to NumPy conversions; fall back to CPU
        return torch.device("cpu")
    return torch.device("cpu")


def main() -> int:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = select_device(args.device)

    model, df, _ = init_df("./DeepFilterNet2", config_allow_defaults=True)
    model = model.to(device=device).eval()

    sr = args.sr or config("sr", 48000, int, section="df")
    audio, meta = load_audio(args.input, sr)

    # Trim long files
    max_len = args.max_seconds * sr
    if audio.shape[-1] > max_len:
        audio = audio[..., :max_len]

    # Mono downmix if multi-channel
    if audio.dim() > 1 and audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)

    # Enhance (keep everything on CPU for compatibility)
    enhanced = enhance(model.to(device), df, audio.to(device)).cpu()

    # If original sample rate differs, resample back for saving
    out_sr = meta.sample_rate if meta.sample_rate > 0 else sr
    if out_sr != sr:
        enhanced = resample(enhanced, sr, out_sr)
        audio = resample(audio, sr, out_sr)

    noisy_path = os.path.join(args.output_dir, os.path.basename(os.path.splitext(args.input)[0]) + "_noisy.wav")
    enh_path = os.path.join(args.output_dir, os.path.basename(os.path.splitext(args.input)[0]) + "_enhanced.wav")

    save_audio(noisy_path, audio, out_sr)
    save_audio(enh_path, enhanced, out_sr)

    print(f"Saved noisy: {noisy_path}")
    print(f"Saved enhanced: {enh_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
