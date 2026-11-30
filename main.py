import os, uuid, shutil, subprocess, threading, time
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("DATA_DIR", BASE / "data"))
UPLOADS, OUTPUTS, WORK = DATA / "uploads", DATA / "outputs", DATA / "work"
for p in (UPLOADS, OUTPUTS, WORK): p.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Upscale AI Studio", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(BASE / "app" / "static")), name="static")
jobs = {}
lock = threading.Lock()
ALLOWED_IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

@app.get("/", response_class=HTMLResponse)
def home():
    return (BASE / "app" / "static" / "index.html").read_text(encoding="utf-8")

@app.get("/api/health")
def health():
    try:
        import torch
        gpu = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if gpu else None
    except Exception:
        gpu, gpu_name = False, None
    return {"ok": True, "gpu_available": gpu, "gpu_name": gpu_name, "engine": "Real-ESRGAN", "ffmpeg": shutil.which("ffmpeg") is not None}

def update(job_id, **kwargs):
    with lock:
        jobs[job_id].update(kwargs)

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout)[-2500:])
    return p

def load_upscaler():
    import torch
    from realesrgan import RealESRGANer
    from basicsr.archs.rrdbnet_arch import RRDBNet
    model_path = os.getenv("REALESRGAN_MODEL", str(BASE / "models" / "RealESRGAN_x4plus.pth"))
    if not Path(model_path).exists():
        raise RuntimeError("KI-Modell fehlt. Bitte models/RealESRGAN_x4plus.pth herunterladen (siehe README).")
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    return RealESRGANer(scale=4, model_path=model_path, model=model,
                        tile=int(os.getenv("AI_TILE", "0")), tile_pad=10,
                        pre_pad=0, half=torch.cuda.is_available())

def enhance_array(img, settings):
    # Sliders are applied as real image operations after neural inference.
    def amount(k): return max(0.0, min(1.0, float(settings.get(k, 0)) / 100.0))
    detail = amount("detail")
    sharpen = amount("sharpen")
    denoise = amount("denoise")
    deblur = amount("deblur")
    compression = amount("compression")
    recover = amount("recover")
    grain = amount("grain")

    if denoise > 0:
        h = int(2 + denoise * 13)
        img = cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)
    if compression > 0:
        # Edge-preserving smoothing reduces block/ringing artifacts.
        sm = cv2.bilateralFilter(img, 5, 18 + 45 * compression, 18 + 45 * compression)
        img = cv2.addWeighted(img, 1.0, sm, -0.22 * compression, 0)
    if detail > 0 or recover > 0 or deblur > 0 or sharpen > 0:
        strength = min(2.2, 0.15 + 0.85 * detail + 0.65 * recover + 0.45 * deblur + 0.6 * sharpen)
        blur = cv2.GaussianBlur(img, (0, 0), 1.0)
        img = cv2.addWeighted(img, 1.0 + strength, blur, -strength, 0)
    if grain > 0:
        noise = np.random.normal(0, 3.0 * grain, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img

def process_image(src: Path, dst: Path, settings: dict, scale: int):
    from PIL import Image
    upsampler = load_upscaler()
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None: raise RuntimeError("Die Bilddatei konnte nicht gelesen werden.")
    output, _ = upsampler.enhance(img, outscale=4)
    if scale != 4:
        h, w = output.shape[:2]
        output = cv2.resize(output, (w * scale // 4, h * scale // 4), interpolation=cv2.INTER_LANCZOS4)
    output = enhance_array(output, settings)
    if not cv2.imwrite(str(dst), output): raise RuntimeError("Ausgabedatei konnte nicht gespeichert werden.")

def process_video(src: Path, dst: Path, settings: dict, scale: int, job_id: str):
    frame_dir = WORK / job_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    out_dir = frame_dir / "enhanced"
    out_dir.mkdir()
    probe = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height,r_frame_rate,nb_frames", "-of", "json", str(src)])
    import json as _json
    info = _json.loads(probe.stdout)["streams"][0]
    fps = info.get("r_frame_rate", "25/1")
    total = int(info.get("nb_frames") or 0)
    run(["ffmpeg", "-y", "-i", str(src), "-vsync", "0", str(frame_dir / "%08d.png")])
    frames = sorted(frame_dir.glob("*.png"))
    if not frames: raise RuntimeError("Im Video wurden keine Frames gefunden.")
    upsampler = load_upscaler()
    for i, frame in enumerate(frames):
        im = cv2.imread(str(frame), cv2.IMREAD_COLOR)
        if im is None: continue
        out, _ = upsampler.enhance(im, outscale=4)
        if scale != 4:
            h, w = out.shape[:2]
            out = cv2.resize(out, (w * scale // 4, h * scale // 4), interpolation=cv2.INTER_LANCZOS4)
        out = enhance_array(out, settings)
        cv2.imwrite(str(out_dir / frame.name), out)
        update(job_id, progress=10 + int(80 * (i + 1) / len(frames)),
               message=f"KI verarbeitet Frame {i+1} von {len(frames)}")
    pattern = str(out_dir / "%08d.png")
    silent = frame_dir / "silent.mp4"
    run(["ffmpeg", "-y", "-framerate", fps, "-i", pattern, "-c:v", "libx264",
         "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(silent)])
    # Keep original audio when present.
    run(["ffmpeg", "-y", "-i", str(silent), "-i", str(src), "-map", "0:v:0", "-map", "1:a?",
         "-c:v", "copy", "-c:a", "aac", "-shortest", str(dst)])
    shutil.rmtree(frame_dir, ignore_errors=True)

def worker(job_id, src, dst, kind, settings, scale):
    update(job_id, status="processing", progress=3, message="KI-Modell wird geladen …")
    try:
        if kind == "image":
            process_image(src, dst, settings, scale)
        else:
            process_video(src, dst, settings, scale, job_id)
        update(job_id, status="done", progress=100, message="Upscaling abgeschlossen",
               download=f"/api/download/{job_id}")
    except Exception as e:
        update(job_id, status="error", message=str(e), error=str(e))
    finally:
        try: src.unlink(missing_ok=True)
        except Exception: pass

@app.post("/api/upscale")
async def upscale(background_tasks: BackgroundTasks, file: UploadFile = File(...),
                  scale: int = Form(4), mode: str = Form("auto"),
                  compression: int = Form(42), detail: int = Form(95),
                  sharpen: int = Form(95), denoise: int = Form(94),
                  deblur: int = Form(8), antialias: int = Form(55),
                  grain: int = Form(0), recover: int = Form(86)):
    if scale not in (2, 4, 8): raise HTTPException(400, "Scale muss 2x, 4x oder 8x sein.")
    ext = Path(file.filename or "").suffix.lower()
    kind = "image" if ext in ALLOWED_IMAGE else "video" if ext in ALLOWED_VIDEO else None
    if not kind: raise HTTPException(400, "Dateiformat nicht unterstützt.")
    job_id = uuid.uuid4().hex
    src = UPLOADS / f"{job_id}{ext}"
    dst = OUTPUTS / f"{job_id}_{'upscaled' + ext}"
    max_bytes = int(os.getenv("MAX_UPLOAD_MB", "1024")) * 1024 * 1024
    size = 0
    with src.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                out.close(); src.unlink(missing_ok=True)
                raise HTTPException(413, "Datei ist zu groß.")
            out.write(chunk)
    settings = {"compression": compression, "detail": detail, "sharpen": sharpen,
                "denoise": denoise, "deblur": deblur, "antialias": antialias,
                "grain": grain, "recover": recover}
    with lock:
        jobs[job_id] = {"id": job_id, "status": "queued", "progress": 0,
                        "message": "In Warteschlange", "kind": kind, "filename": file.filename}
    background_tasks.add_task(worker, job_id, src, dst, kind, settings, scale)
    return {"job_id": job_id, "kind": kind}

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with lock:
        if job_id not in jobs: raise HTTPException(404, "Job nicht gefunden.")
        return dict(jobs[job_id])

@app.get("/api/download/{job_id}")
def download(job_id: str):
    with lock:
        job = jobs.get(job_id)
    if not job or job.get("status") != "done": raise HTTPException(404, "Ergebnis noch nicht verfügbar.")
    matches = list(OUTPUTS.glob(f"{job_id}_upscaled*"))
    if not matches: raise HTTPException(404, "Ausgabedatei nicht gefunden.")
    return FileResponse(matches[0], filename=matches[0].name)
