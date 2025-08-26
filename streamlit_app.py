import os
import time
from typing import List

import numpy as np
import pandas as pd
import streamlit as st
import torch

from df import config
from df.enhance import enhance, init_df, load_audio, save_audio


def list_audio_files(folder: str) -> List[str]:
    exts = (".wav", ".flac", ".mp3", ".m4a")
    if not os.path.isdir(folder):
        return []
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
    start = int(torch.randint(0, max_start + 1, ()).item()) if max_start > 0 else 0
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


@st.cache_resource(show_spinner=False)
def load_model_cpu():
    model, df_state, _ = init_df("./DeepFilterNet2", config_allow_defaults=True)
    model = model.to(device=torch.device("cpu")).eval()
    return model, df_state


def ui_noise_generation():
    st.subheader("1) Generate Noisy Files")
    # Ensure DF config is loaded
    _model, _df_state = load_model_cpu()
    col1, col2 = st.columns(2)
    with col1:
        clean_dir = st.text_input("Clean folder (source)", value="./source")
        noise_src = st.text_input("Noise folder (can be same as source)", value="./source")
    with col2:
        out_dir = st.text_input("Output folder for noisy files", value="./outputs_batch/noise")
        snr = st.slider("Noise SNR (dB)", min_value=-10, max_value=30, value=10, step=1)

    if st.button("Generate noisy files", type="primary"):
        sr_df = config("sr", 48000, int, section="df")
        os.makedirs(out_dir, exist_ok=True)
        clean_files = list_audio_files(clean_dir)
        noise_files = list_audio_files(noise_src)
        if not clean_files:
            st.error("No audio files found in clean folder.")
            return
        if not noise_files:
            st.warning("No audio files found in noise folder. Falling back to clean folder as noise source.")
            noise_files = clean_files
        progress = st.progress(0, text="Mixing...")
        for idx, clean_path in enumerate(clean_files):
            try:
                clean_audio, _ = load_audio(clean_path, sr_df)
                noise_audio, _ = load_audio(noise_files[idx % len(noise_files)], sr_df)
                mixed = mix_at_snr(clean_audio, noise_audio, float(snr))
                stem = os.path.splitext(os.path.basename(clean_path))[0]
                out_noisy = os.path.join(out_dir, f"{stem}_noisy.wav")
                save_audio(out_noisy, mixed, sr_df)
            except Exception as e:
                st.warning(f"Failed to process {clean_path}: {e}")
            progress.progress(int((idx + 1) / max(1, len(clean_files)) * 100))
        st.success(f"Generated noisy files in {out_dir}")


def ui_enhancement():
    st.subheader("2) Enhance Folder")
    col1, col2 = st.columns(2)
    with col1:
        src_dir = st.text_input("Enhancement source folder", value="./outputs_batch/noise")
    with col2:
        out_dir = st.text_input("Output folder for enhanced files", value="./outputs_batch/enhanced")

    if st.button("Enhance all files", type="primary"):
        model, df_state = load_model_cpu()
        sr_df = config("sr", 48000, int, section="df")
        os.makedirs(out_dir, exist_ok=True)
        files = list_audio_files(src_dir)
        if not files:
            st.error("No audio files found in source folder.")
            return
        progress = st.progress(0, text="Enhancing...")
        t0 = time.time()
        for idx, in_path in enumerate(files):
            try:
                audio, _ = load_audio(in_path, sr_df)
                if audio.dim() > 1 and audio.shape[0] > 1:
                    audio = audio.mean(dim=0, keepdim=True)
                enhanced = enhance(model, df_state, audio.cpu()).cpu()
                stem = os.path.splitext(os.path.basename(in_path))[0]
                out_enh = os.path.join(out_dir, f"{stem}_enhanced.wav")
                save_audio(out_enh, enhanced, sr_df)
            except Exception as e:
                st.warning(f"Failed to enhance {in_path}: {e}")
            progress.progress(int((idx + 1) / max(1, len(files)) * 100))
        st.success(f"Enhanced {len(files)} files in {out_dir} (took {time.time()-t0:.1f}s)")


def main():
    st.set_page_config(page_title="DeepFilterNet2 - Noise & Enhance", layout="wide")
    st.title("DeepFilterNet2 - Noise Generator and Enhancement GUI")
    with st.expander("About", expanded=False):
        st.write("Add noise at a chosen SNR to a folder of audio files, then enhance them using DeepFilterNet2.")
    ui_noise_generation()
    st.divider()
    ui_enhancement()
    st.divider()
    ui_dnsmos_scoring()


def ui_dnsmos_scoring():
    st.subheader("3) DNSMOS Scoring")
    col1, col2, col3 = st.columns(3)
    with col1:
        noisy_dir = st.text_input("Folder A (e.g., noisy)", value="./outputs_batch/noise")
    with col2:
        enhanced_dir = st.text_input("Folder B (optional, e.g., enhanced)", value="")
    with col3:
        dnsmos_sr = st.selectbox("DNSMOS sample rate", options=[16000, 48000], index=0)

    if st.button("Compute DNSMOS table"):
        try:
            from speechmos import dnsmos  # type: ignore
        except Exception:
            st.error("speechmos not installed. Install requirements or run: pip install speechmos onnxruntime librosa soundfile")
            return

        def base_from_stem(stem: str) -> str:
            # Iteratively strip known suffixes to collapse to original recording name
            changed = True
            while changed:
                changed = False
                for suf in ("_noisy_enhanced", "_enhanced", "_noisy"):
                    if stem.endswith(suf):
                        stem = stem[: -len(suf)]
                        changed = True
            return stem

        def map_by_base(folder: str, kind: str) -> dict:
            # kind: 'noisy' -> only *_noisy; 'enhanced' -> only *_enhanced
            paths = list_audio_files(folder)
            mapping = {}
            for p in paths:
                stem = os.path.splitext(os.path.basename(p))[0]
                if kind == "noisy" and not stem.endswith("_noisy"):
                    continue
                if kind == "enhanced" and not stem.endswith("_enhanced"):
                    continue
                base = base_from_stem(stem)
                mapping[base] = p
            return mapping

        rows = []
        noisy_map = map_by_base(noisy_dir, kind="noisy") if noisy_dir else {}
        enh_map = map_by_base(enhanced_dir, kind="enhanced") if enhanced_dir else {}
        stems = sorted(set(noisy_map.keys()) | set(enh_map.keys()))
        prog = st.progress(0, text="Scoring...")
        for i, stem in enumerate(stems):
            noisy_score = None
            enh_score = None
            try:
                if stem in noisy_map:
                    res = dnsmos.run(noisy_map[stem], int(dnsmos_sr))
                    noisy_score = float(res.get("ovrl_mos", list(res.values())[0]) if isinstance(res, dict) else res)
            except Exception:
                pass
            try:
                if stem in enh_map:
                    res = dnsmos.run(enh_map[stem], int(dnsmos_sr))
                    enh_score = float(res.get("ovrl_mos", list(res.values())[0]) if isinstance(res, dict) else res)
            except Exception:
                pass
            delta = (None if (noisy_score is None or enh_score is None) else (enh_score - noisy_score))
            rows.append({
                "stem": stem,
                "noisy_path": noisy_map.get(stem),
                "enhanced_path": enh_map.get(stem),
                "dnsmos_noisy": noisy_score,
                "dnsmos_enhanced": enh_score,
                "dnsmos_delta": delta,
            })
            prog.progress(int((i + 1) / max(1, len(stems)) * 100))
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
        if not df.empty:
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV", data=csv, file_name="dnsmos_results_streamlit.csv", mime="text/csv")


if __name__ == "__main__":
    main()


