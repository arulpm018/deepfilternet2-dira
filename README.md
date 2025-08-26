---
title: DeepFilterNet2
emoji: 💩
colorFrom: gray
colorTo: red
sdk: gradio
app_file: app.py
sdk_version: 3.17.1
pinned: false
license: apache-2.0
---

DeepFilterNet2 local demo and batch enhancement utilities.

### Quickstart

1) Create and activate a Python 3.10 environment (recommended)

```bash
conda create -n dfn2_py310 python=3.10 -y
conda activate dfn2_py310
```

2) Install dependencies

```bash
pip install -r requirements.txt
```

3) Run the Gradio demo (optional)

```bash
python app.py
```

### CLI enhancement (single file)

```bash
python cli.py ./samples/p232_013_clean.wav --output-dir ./outputs --max-seconds 5
```

### Batch pipeline with DNSMOS

The batch pipeline can optionally:
- generate noisy files by mixing clean audio with noise at a chosen SNR
- enhance all noisy files using DeepFilterNet2
- compute DNSMOS scores for noisy and enhanced audio (non-intrusive)

Install DNSMOS dependencies (already included in `requirements.txt`). If you installed requirements, you can skip this step:

```bash
pip install onnxruntime==1.22.1 speechmos==0.0.1.1 librosa==0.11.0 soundfile==0.13.1
```

Run the end-to-end pipeline on the `samples` folder, creating noisy files at 10 dB SNR, enhancing them, and computing DNSMOS at 16 kHz:

```bash
python batch_process.py ./samples \
  --output-dir ./outputs_batch \
  --dnsmos-sr 16000 \
  --make-noise \
  --snr 10
```

Optional: provide a separate noise source folder for mixing via `--noise-src`:

```bash
python batch_process.py ./samples \
  --output-dir ./outputs_batch \
  --dnsmos-sr 16000 \
  --make-noise \
  --noise-src ./noise_bank \
  --snr 5
```

Outputs:
- Noisy WAVs: `outputs_batch/noise/*.wav`
- Enhanced WAVs: `outputs_batch/noise/*_enhanced.wav`
- Aggregated DNSMOS CSV: `outputs_batch/dnsmos_results.csv` (includes per-file scores and delta)

Notes:
- The pipeline runs on CPU by default for compatibility with DNSMOS and feature extraction.
- DNSMOS expects mono WAV at the requested sample rate (e.g., 16 kHz). The script resamples as needed for scoring.
- If you see import errors for DNSMOS, ensure the versions in `requirements.txt` are installed in your active environment.

### Streamlit GUI (Noise + Enhance)

Launch the GUI to interactively create noisy folders and enhance audio:

```bash
streamlit run streamlit_app.py
```

Features:
- Select a clean source folder and a noise folder; set SNR and generate noisy files to an output folder.
- Select any folder (clean or noisy) to enhance with DeepFilterNet2.
