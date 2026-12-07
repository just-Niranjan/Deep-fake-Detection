---
title: Robust Deepfake Detection
emoji: 🕵️
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 5.47.2
app_file: app.py
pinned: false
license: mit
---

# Robust Deepfake Detection

Gradio demo for DINOv3-Small + LoRA deepfake scoring (F1 CLS and F2 MAC).

## Setup on Hugging Face

1. Create a Gradio Space (Blank + ZeroGPU Free or CPU basic).
2. Upload **everything inside this `hf_space` folder** (keep the same layout).
3. In Space **Settings → Secrets**, add `HF_TOKEN` (needed for gated DINOv3). Accept the model license on `facebook/dinov3-vits16-pretrain-lvd1689m` while logged in.
4. Wait until the Space is **Running**, then open the **App** tab and upload a face image. The first prediction downloads the backbone and can take a few minutes.

Pinned stack: Gradio `5.47.2` + `huggingface_hub<1.0` (avoids old Gradio/`HfFolder` and Pydantic API-info crashes) plus `scipy` / `scikit-learn` / `accelerate` for the dinomac import path.

Do not upload the full training `Dataset/`.
