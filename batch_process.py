import argparse
import os
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import random
import torch

from df import config
from df.enhance import enhance, init_df, load_audio, save_audio
from df.io import resample


@dataclass
class CsvSpec:
    kind: str  # "filelist" or "waveform"
    path_col: Optional[str] = None
    sample_rate: Optional[int] = None


def detect_csv_spec(csv_path: str) -> CsvSpec:
    dfp = pd.read_csv(csv_path)
    # Heuristic: if any column contains strings ending with audio extensions, treat as file list
    for col in dfp.columns:
        series = dfp[col].astype(str)
        if series.str.contains(r"\.(wav|flac|mp3|m4a)$", case=False, regex=True).any():
            return CsvSpec(kind="filelist", path_col=col)
    # Otherwise assume first column holds waveform samples; infer sample_rate from header if present
    sr = None
    for key in dfp.columns:
        if str(key).lower() in ("sr", "sample_rate", "samplerate"):
            try:
                sr_val = int(dfp[key].iloc[0])
                if 4000 <= sr_val <= 192000:
                    sr = sr_val
            except Exception:
                pass
    return CsvSpec(kind="waveform", sample_rate=sr)


def read_waveform_from_csv(csv_path: str, sample_rate: int) -> Tuple[torch.Tensor, int]:
    dfp = pd.read_csv(csv_path)
    # Use all numeric columns as channels, or a single numeric column as mono
    numeric_cols = dfp.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError(f"No numeric columns found in {csv_path} to interpret as waveform")
    data = dfp[numeric_cols].to_numpy(dtype=np.float32)
    # Shape to [C, T]
    if data.ndim == 1:
        data = data[None, :]
    else:
        data = data.T
    audio = torch.from_numpy(data)
    # Normalize if values exceed [-1, 1]
    max_abs = audio.abs().max().item()
    if max_abs > 1.0:
        audio = audio / max_abs
    return audio, sample_rate


def get_dnsmos_score(wav_path: str, sr: int) -> Optional[float]:
    try:
        from speechmos import dnsmos  # type: ignore
    except Exception:
        return None
    try:
        score = dnsmos.run(wav_path, sr)
        # Some implementations return dict; handle both
        if isinstance(score, dict):
            # Prefer overall quality key if present
            for key in ("ovrl_mos", "MOS", "score", "dnsmos"):
                if key in score:
                    return float(score[key])
            # Fallback to first value
            return float(list(score.values())[0])
        return float(score)
    except Exception:
        return None


def process_audio_tensor(model, df_state, audio: torch.Tensor, sr: int, out_sr: Optional[int], out_noisy: str, out_enh: str) -> Tuple[str, str, int]:
    # Ensure mono 1 x T
    if audio.dim() > 1 and audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    # Enhance on CPU for interop
    enhanced = enhance(model, df_state, audio.cpu()).cpu()
    save_sr = out_sr if out_sr is not None else sr
    if save_sr != sr:
        enhanced = resample(enhanced, sr, save_sr)
        audio = resample(audio, sr, save_sr)
    save_audio(out_noisy, audio, save_sr)
    save_audio(out_enh, enhanced, save_sr)
    return out_noisy, out_enh, save_sr


def process_csv(csv_path: str, output_dir: str, model, df_state, sr_df: int, dnsmos_sr: int, force_out_sr: Optional[int]) -> List[dict]:
    spec = detect_csv_spec(csv_path)
    results: List[dict] = []
    base = os.path.splitext(os.path.basename(csv_path))[0]
    csv_output_dir = os.path.join(output_dir, base)
    os.makedirs(csv_output_dir, exist_ok=True)

    if spec.kind == "filelist":
        dfp = pd.read_csv(csv_path)
        paths = dfp[spec.path_col].astype(str).tolist() if spec.path_col else []
        for p in paths:
            in_path = p if os.path.isabs(p) else os.path.join(os.path.dirname(csv_path), p)
            try:
                audio, meta = load_audio(in_path, sr_df)
            except Exception as e:
                results.append({"source_csv": csv_path, "input": in_path, "error": str(e)})
                continue
            stem = os.path.splitext(os.path.basename(in_path))[0]
            out_noisy = os.path.join(csv_output_dir, f"{stem}_noisy.wav")
            out_enh = os.path.join(csv_output_dir, f"{stem}_enhanced.wav")
            noisy_path, enh_path, save_sr = process_audio_tensor(model, df_state, audio, sr_df, force_out_sr, out_noisy, out_enh)
            dnsmos_noisy = get_dnsmos_score(noisy_path, dnsmos_sr)
            dnsmos_enh = get_dnsmos_score(enh_path, dnsmos_sr)
            results.append({
                "source_csv": csv_path,
                "input": in_path,
                "noisy": noisy_path,
                "enhanced": enh_path,
                "save_sr": save_sr,
                "dnsmos_noisy": dnsmos_noisy,
                "dnsmos_enhanced": dnsmos_enh,
                "dnsmos_delta": (None if (dnsmos_noisy is None or dnsmos_enh is None) else (dnsmos_enh - dnsmos_noisy)),
            })
    else:
        # waveform rows
        wave_sr = spec.sample_rate or sr_df
        try:
            audio, _ = read_waveform_from_csv(csv_path, wave_sr)
        except Exception as e:
            results.append({"source_csv": csv_path, "error": str(e)})
            return results
        out_noisy = os.path.join(csv_output_dir, f"{base}_noisy.wav")
        out_enh = os.path.join(csv_output_dir, f"{base}_enhanced.wav")
        noisy_path, enh_path, save_sr = process_audio_tensor(model, df_state, audio, wave_sr, force_out_sr, out_noisy, out_enh)
        dnsmos_noisy = get_dnsmos_score(noisy_path, dnsmos_sr)
        dnsmos_enh = get_dnsmos_score(enh_path, dnsmos_sr)
        results.append({
            "source_csv": csv_path,
            "input": csv_path,
            "noisy": noisy_path,
            "enhanced": enh_path,
            "save_sr": save_sr,
            "dnsmos_noisy": dnsmos_noisy,
            "dnsmos_enhanced": dnsmos_enh,
            "dnsmos_delta": (None if (dnsmos_noisy is None or dnsmos_enh is None) else (dnsmos_enh - dnsmos_noisy)),
        })
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch pipeline: optional noise mix -> enhance -> DNSMOS")
    p.add_argument("input_dir", help="Directory containing CSVs or clean audio files")
    p.add_argument("--output-dir", default="./outputs_batch", help="Output directory root")
    p.add_argument("--dnsmos-sr", type=int, default=16000, help="Sample rate for DNSMOS scoring (commonly 16000)")
    p.add_argument("--save-sr", type=int, default=None, help="Force output WAV sample rate (default: DeepFilterNet sr)")
    # Noise mixing options
    p.add_argument("--make-noise", action="store_true", help="Create noisy versions of input audio before enhancement")
    p.add_argument("--noise-src", default=None, help="Directory containing noise audio (default: input_dir)")
    p.add_argument("--noise-dir", default=None, help="Where to save generated noisy files (default: <output-dir>/noise)")
    p.add_argument("--snr", type=float, default=10.0, help="SNR in dB for mixing noise into clean (default: 10 dB)")
    return p.parse_args()


def list_audio_files(folder: str) -> List[str]:
    exts = (".wav", ".flac", ".mp3", ".m4a")
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts)]
    files.sort()
    return files


def mix_at_snr(clean: torch.Tensor, noise: torch.Tensor, snr_db: float, eps: float = 1e-10) -> torch.Tensor:
    clean = torch.as_tensor(clean).mean(0, keepdim=True)
    noise = torch.as_tensor(noise).mean(0, keepdim=True)
    if noise.shape[1] < clean.shape[1]:
        repeat = int(np.ceil(clean.shape[1] / noise.shape[1]))
        noise = noise.repeat((1, repeat))
    max_start = int(noise.shape[1] - clean.shape[1])
    start = random.randint(0, max_start) if max_start > 0 else 0
    noise = noise[:, start : start + clean.shape[1]]
    e_speech = torch.mean(clean.pow(2)) + eps
    e_noise = torch.mean(noise.pow(2)) + eps
    k = torch.sqrt((e_noise / e_speech) * 10 ** (snr_db / 10) + eps)
    noise = noise / k
    mixture = clean + noise
    max_m = mixture.abs().max()
    if max_m > 1:
        mixture = mixture / max_m
    return mixture


def generate_noisy_folder(clean_dir: str, noise_src_dir: str, out_dir: str, sr_df: int, snr_db: float) -> str:
    os.makedirs(out_dir, exist_ok=True)
    clean_files = list_audio_files(clean_dir)
    noise_files = list_audio_files(noise_src_dir)
    noise_files = [p for p in noise_files if os.path.abspath(p) not in set(map(os.path.abspath, clean_files))]
    if not noise_files:
        # If no separate noise, allow reusing clean dir (will still work if files are different)
        noise_files = clean_files
    for idx, clean_path in enumerate(clean_files):
        try:
            clean_audio, _ = load_audio(clean_path, sr_df)
        except Exception:
            continue
        noise_path = noise_files[idx % len(noise_files)]
        try:
            noise_audio, _ = load_audio(noise_path, sr_df)
        except Exception:
            continue
        mixed = mix_at_snr(clean_audio, noise_audio, snr_db)
        stem = os.path.splitext(os.path.basename(clean_path))[0]
        out_noisy = os.path.join(out_dir, f"{stem}_noisy.wav")
        save_audio(out_noisy, mixed, sr_df)
    return out_dir


def main() -> int:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize DF on CPU for compatibility
    model, df_state, _ = init_df("./DeepFilterNet2", config_allow_defaults=True)
    model = model.to(device=torch.device("cpu")).eval()
    sr_df = config("sr", 48000, int, section="df")

    # Optional: generate noisy folder first
    process_dir = args.input_dir
    if args.make_noise:
        noise_src = args.noise_src or args.input_dir
        noise_out = args.noise_dir or os.path.join(args.output_dir, "noise")
        process_dir = generate_noisy_folder(args.input_dir, noise_src, noise_out, sr_df, args.snr)

    # Gather CSVs; if none, process audio files directly
    csv_files = [os.path.join(process_dir, f) for f in os.listdir(process_dir) if f.lower().endswith(".csv")]
    csv_files.sort()
    all_results: List[dict] = []
    if csv_files:
        for csv_path in csv_files:
            res = process_csv(csv_path, args.output_dir, model, df_state, sr_df, args.dnsmos_sr, args.save_sr)
            all_results.extend(res)
    else:
        # Process audio files in folder
        audio_files = list_audio_files(process_dir)
        audio_files.sort()
        base = os.path.basename(os.path.normpath(process_dir))
        folder_output_dir = os.path.join(args.output_dir, base)
        os.makedirs(folder_output_dir, exist_ok=True)
        for in_path in audio_files:
            try:
                audio, meta = load_audio(in_path, sr_df)
            except Exception as e:
                all_results.append({"source_csv": None, "input": in_path, "error": str(e)})
                continue
            stem = os.path.splitext(os.path.basename(in_path))[0]
            out_noisy = os.path.join(folder_output_dir, f"{stem}_noisy.wav")
            out_enh = os.path.join(folder_output_dir, f"{stem}_enhanced.wav")
            noisy_path, enh_path, save_sr = process_audio_tensor(model, df_state, audio, sr_df, args.save_sr, out_noisy, out_enh)
            dnsmos_noisy = get_dnsmos_score(noisy_path, args.dnsmos_sr)
            dnsmos_enh = get_dnsmos_score(enh_path, args.dnsmos_sr)
            all_results.append({
                "source_csv": None,
                "input": in_path,
                "noisy": noisy_path,
                "enhanced": enh_path,
                "save_sr": save_sr,
                "dnsmos_noisy": dnsmos_noisy,
                "dnsmos_enhanced": dnsmos_enh,
                "dnsmos_delta": (None if (dnsmos_noisy is None or dnsmos_enh is None) else (dnsmos_enh - dnsmos_noisy)),
            })

    # Save aggregated results
    agg_path = os.path.join(args.output_dir, "dnsmos_results.csv")
    pd.DataFrame(all_results).to_csv(agg_path, index=False)
    print(f"Saved aggregated results: {agg_path}")
    # Print a small summary
    try:
        dfres = pd.DataFrame(all_results)
        valid = dfres.dropna(subset=["dnsmos_noisy", "dnsmos_enhanced"]).copy()
        if not valid.empty:
            delta_mean = float((valid["dnsmos_enhanced"] - valid["dnsmos_noisy"]).mean())
            print(f"Average DNSMOS delta (enh - noisy): {delta_mean:.3f} over {len(valid)} files")
        else:
            print("No valid DNSMOS scores computed. Ensure 'speechmos' is installed: pip install speechmos")
    except Exception:
        pass

    return 0


if __name__ == "__main__":
    sys.exit(main())


