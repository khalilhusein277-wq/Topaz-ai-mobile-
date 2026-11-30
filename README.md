# Upscale AI Studio

Full-stack dark web app for genuine AI photo and video upscaling.

## What works

- Real-ESRGAN neural super-resolution for images.
- Video processing frame-by-frame with Real-ESRGAN.
- FFmpeg extracts/reassembles video and preserves source audio when present.
- 2x / 4x / 8x output sizing (the x4 neural model is used; 2x/8x are resized around the x4 inference).
- User controls for compression cleanup, detail, sharpening, denoise, deblur/detail recovery and grain.
- Upload, background job status, progress updates and downloadable output.
- GPU detection via PyTorch CUDA.

## Recommended: NVIDIA GPU with Docker

Requirements: Linux server or workstation with NVIDIA GPU, NVIDIA driver, Docker Engine and NVIDIA Container Toolkit.

```bash
docker compose up --build
```

Open http://localhost:8000

First build downloads the RealESRGAN_x4plus model weights. The model file is placed in `models/`.

## Local CPU setup (slow; not recommended for video)

Install FFmpeg, Python 3.10, then:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.1.2 torchvision==0.16.2
pip install -r requirements.txt
mkdir -p models
wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -O models/RealESRGAN_x4plus.pth
uvicorn app.main:app --reload
```

Windows PowerShell activation: `.venv\Scripts\Activate.ps1`.

## Notes / production hardening

This is a runnable starter implementation, not a hosted SaaS deployment. For public production use, add authentication, per-user quotas, object storage, a durable queue (Redis/Celery), worker isolation, rate limits, file retention/deletion policies, monitoring, HTTPS and billing if needed. Video frame-by-frame AI inference is compute-intensive and needs a GPU for practical throughput.

`Improve Detail`, `Sharpen`, `Reduce Noise`, `Fix Compression`, `Deblur`, `Recover Detail` and `Add Noise` are applied as actual post-processing operations. The Real-ESRGAN model is the neural upscaler. The `Anti-Alias / Edge Smooth` value is currently accepted by the API/UI but is not yet mapped to a distinct processing operation. Face-specific restoration and optical-flow frame interpolation are not implemented in this first version.
