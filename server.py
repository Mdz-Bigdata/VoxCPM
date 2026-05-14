import os
import sys

if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import re
import json
import yaml
import datetime
import subprocess
import threading
import tempfile
import numpy as np
import torch
import soundfile as sf
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

from voxcpm.core import VoxCPM
from voxcpm.model.voxcpm import LoRAConfig

_v2_path = project_root / "models" / "openbmb__VoxCPM2"
_v15_path = project_root / "models" / "openbmb__VoxCPM1.5"
if _v2_path.exists():
    default_pretrained_path = str(_v2_path)
elif _v15_path.exists():
    default_pretrained_path = str(_v15_path)
else:
    default_pretrained_path = "openbmb/VoxCPM2"

voxcpm_model: Optional[VoxCPM] = None
asr_model = None
training_process: Optional[subprocess.Popen] = None
training_log = ""
training_status = "idle"

from funasr import AutoModel


def get_or_load_asr():
    global asr_model
    if asr_model is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        asr_model = AutoModel(
            model="iic/SenseVoiceSmall",
            disable_update=True,
            log_level="ERROR",
            device=device,
        )
    return asr_model


def get_or_load_model(
    pretrained_path: str = None,
    lora_path: str = None,
    lora_config: LoRAConfig = None,
) -> VoxCPM:
    global voxcpm_model
    base = pretrained_path or default_pretrained_path

    if lora_config is None and lora_path:
        lora_config = LoRAConfig(enable_lm=True, enable_dit=True, enable_proj=False)

    if voxcpm_model is None:
        voxcpm_model = VoxCPM.from_pretrained(
            hf_model_id=base,
            load_denoiser=True,
            optimize=False,
            lora_config=lora_config,
            lora_weights_path=lora_path,
        )
    elif lora_path:
        try:
            voxcpm_model.load_lora(lora_path)
            voxcpm_model.set_lora_enabled(True)
        except Exception:
            voxcpm_model = VoxCPM.from_pretrained(
                hf_model_id=base,
                load_denoiser=True,
                optimize=False,
                lora_config=lora_config,
                lora_weights_path=lora_path,
            )
    else:
        voxcpm_model.set_lora_enabled(False)

    return voxcpm_model


def detect_sample_rate(pretrained_path: str) -> Optional[int]:
    if os.path.isdir(pretrained_path):
        config_file = os.path.join(pretrained_path, "config.json")
    else:
        try:
            from huggingface_hub import hf_hub_download
            config_file = hf_hub_download(repo_id=pretrained_path, filename="config.json")
        except Exception:
            return None
    if not os.path.isfile(config_file):
        return None
    try:
        with open(config_file, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return int(cfg["audio_vae_config"]["sample_rate"])
    except Exception:
        return None


def scan_lora_checkpoints(root_dir="lora"):
    checkpoints = []
    if not os.path.exists(root_dir):
        os.makedirs(root_dir, exist_ok=True)
    for root, dirs, files in os.walk(root_dir):
        if "lora_weights.safetensors" in files:
            rel_path = os.path.relpath(root, root_dir)
            base_model = None
            lora_config_file = os.path.join(root, "lora_config.json")
            if os.path.exists(lora_config_file):
                try:
                    with open(lora_config_file, "r", encoding="utf-8") as f:
                        lora_info = json.load(f)
                    base_model = lora_info.get("base_model", None)
                except Exception:
                    pass
            checkpoints.append({"path": rel_path, "base_model": base_model})
    return sorted(checkpoints, key=lambda x: x["path"], reverse=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("VoxCPM API Server starting...", file=sys.stderr)
    yield
    print("VoxCPM API Server shutting down...", file=sys.stderr)


app = FastAPI(title="VoxCPM API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_dir = project_root / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


# ---------- Models ----------

class VoiceDesignRequest(BaseModel):
    text: str
    control: str = ""
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    normalize: bool = False

class ControllableCloneRequest(BaseModel):
    text: str
    control: str = ""
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    normalize: bool = False
    denoise: bool = False

class UltimateCloneRequest(BaseModel):
    text: str
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    normalize: bool = False
    denoise: bool = False

class LoRATrainRequest(BaseModel):
    pretrained_path: str = default_pretrained_path
    train_manifest: str = "examples/train_data_example.jsonl"
    val_manifest: str = ""
    learning_rate: float = 1e-4
    num_iters: int = 2000
    batch_size: int = 1
    lora_rank: int = 32
    lora_alpha: int = 16
    save_interval: int = 1000
    output_name: str = ""
    grad_accum_steps: int = 1
    num_workers: int = 2
    log_interval: int = 10
    valid_interval: int = 1000
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int = 0
    sample_rate: int = 44100
    max_grad_norm: float = 1.0
    enable_lm: bool = True
    enable_dit: bool = True
    enable_proj: bool = False
    dropout: float = 0.0
    tensorboard_path: str = ""
    hf_model_id: str = ""
    distribute: bool = False

class LoRAInferRequest(BaseModel):
    text: str
    lora_selection: str = "None"
    pretrained_path: str = default_pretrained_path
    cfg_scale: float = 2.0
    inference_steps: int = 10
    seed: int = -1
    prompt_text: str = ""

class BatchRequest(BaseModel):
    texts: list[str]
    control: str = ""
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    normalize: bool = False
    denoise: bool = False
    pretrained_path: str = default_pretrained_path
    lora_path: str = ""

class ValidateRequest(BaseModel):
    manifest_path: str
    sample_rate: int = 16000
    max_samples: int = 0
    verbose: bool = False


# ---------- API Endpoints ----------

@app.get("/")
async def serve_frontend():
    index_file = frontend_dir / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return JSONResponse({"message": "VoxCPM API is running. Frontend not found."})


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "model_loaded": voxcpm_model is not None}


@app.get("/api/model/info")
async def model_info():
    loaded = voxcpm_model is not None
    return {
        "model_loaded": loaded,
        "default_pretrained_path": default_pretrained_path,
        "device": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu",
    }


@app.post("/api/voice-design")
async def voice_design(req: VoiceDesignRequest):
    try:
        model = get_or_load_model()
        control = re.sub(r"[()（）]", "", req.control).strip()
        final_text = f"({control}){req.text}" if control else req.text

        wav = model.generate(
            text=final_text,
            cfg_value=req.cfg_value,
            inference_timesteps=req.inference_timesteps,
            normalize=req.normalize,
        )
        sr = model.tts_model.sample_rate
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="/tmp")
        sf.write(tmp.name, wav, sr)
        return FileResponse(tmp.name, media_type="audio/wav", filename="voice_design.wav")
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/controllable-clone")
async def controllable_clone(
    text: str = Form(...),
    control: str = Form(""),
    cfg_value: float = Form(2.0),
    inference_timesteps: int = Form(10),
    normalize: bool = Form(False),
    denoise: bool = Form(False),
    reference_audio: UploadFile = File(None),
):
    try:
        model = get_or_load_model()
        control_clean = re.sub(r"[()（）]", "", control).strip()
        final_text = f"({control_clean}){text}" if control_clean else text

        ref_path = None
        if reference_audio:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="/tmp") as tmp:
                content = await reference_audio.read()
                tmp.write(content)
                ref_path = tmp.name

        wav = model.generate(
            text=final_text,
            reference_wav_path=ref_path,
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
            normalize=normalize,
            denoise=denoise,
        )
        sr = model.tts_model.sample_rate
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="/tmp")
        sf.write(tmp.name, wav, sr)
        return FileResponse(tmp.name, media_type="audio/wav", filename="controllable_clone.wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ultimate-clone")
async def ultimate_clone(
    text: str = Form(...),
    prompt_text: str = Form(""),
    cfg_value: float = Form(2.0),
    inference_timesteps: int = Form(10),
    normalize: bool = Form(False),
    denoise: bool = Form(False),
    reference_audio: UploadFile = File(...),
):
    try:
        model = get_or_load_model()

        ref_path = None
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="/tmp") as tmp:
            content = await reference_audio.read()
            tmp.write(content)
            ref_path = tmp.name

        actual_prompt_text = prompt_text.strip() if prompt_text.strip() else None
        if not actual_prompt_text and ref_path:
            asr = get_or_load_asr()
            res = asr.generate(input=ref_path, language="auto", use_itn=True)
            actual_prompt_text = res[0]["text"].split("|>")[-1]

        wav = model.generate(
            text=text,
            prompt_wav_path=ref_path,
            prompt_text=actual_prompt_text,
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
            normalize=normalize,
            denoise=denoise,
        )
        sr = model.tts_model.sample_rate
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="/tmp")
        sf.write(tmp.name, wav, sr)
        return FileResponse(tmp.name, media_type="audio/wav", filename="ultimate_clone.wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/asr-recognize")
async def asr_recognize(audio: UploadFile = File(...)):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="/tmp") as tmp:
            content = await audio.read()
            tmp.write(content)
            tmp_path = tmp.name

        asr = get_or_load_asr()
        res = asr.generate(input=tmp_path, language="auto", use_itn=True)
        text = res[0]["text"].split("|>")[-1]
        return {"text": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/lora/checkpoints")
async def list_lora_checkpoints():
    return {"checkpoints": scan_lora_checkpoints()}


@app.post("/api/lora/train")
async def start_lora_training(req: LoRATrainRequest):
    global training_process, training_log, training_status

    if training_process is not None and training_process.poll() is None:
        raise HTTPException(status_code=400, detail="Training is already running!")

    timestamp = req.output_name.strip() if req.output_name.strip() else datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join("lora", timestamp)
    checkpoints_dir = os.path.join(save_dir, "checkpoints")
    logs_dir = os.path.join(save_dir, "logs")
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    detected_sr = detect_sample_rate(req.pretrained_path)
    sample_rate = detected_sr if detected_sr is not None else req.sample_rate

    out_sample_rate = 0
    if os.path.isdir(req.pretrained_path):
        config_file = os.path.join(req.pretrained_path, "config.json")
    else:
        try:
            from huggingface_hub import hf_hub_download
            config_file = hf_hub_download(repo_id=req.pretrained_path, filename="config.json")
        except Exception:
            config_file = ""
    if config_file and os.path.isfile(config_file):
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            out_sr = cfg.get("audio_vae_config", {}).get("out_sample_rate")
            if out_sr:
                out_sample_rate = int(out_sr)
        except Exception:
            pass

    resolved_max_steps = int(req.max_steps) if req.max_steps not in (0, None) else int(req.num_iters)

    config = {
        "pretrained_path": req.pretrained_path,
        "train_manifest": req.train_manifest,
        "val_manifest": req.val_manifest,
        "sample_rate": int(sample_rate),
        "out_sample_rate": out_sample_rate,
        "batch_size": int(req.batch_size),
        "grad_accum_steps": int(req.grad_accum_steps),
        "num_workers": int(req.num_workers),
        "num_iters": int(req.num_iters),
        "log_interval": int(req.log_interval),
        "valid_interval": int(req.valid_interval),
        "save_interval": int(req.save_interval),
        "learning_rate": float(req.learning_rate),
        "weight_decay": float(req.weight_decay),
        "warmup_steps": int(req.warmup_steps),
        "max_steps": resolved_max_steps,
        "max_grad_norm": float(req.max_grad_norm),
        "save_path": checkpoints_dir,
        "tensorboard": req.tensorboard_path if req.tensorboard_path else logs_dir,
        "lambdas": {"loss/diff": 1.0, "loss/stop": 1.0},
        "lora": {
            "enable_lm": bool(req.enable_lm),
            "enable_dit": bool(req.enable_dit),
            "enable_proj": bool(req.enable_proj),
            "r": int(req.lora_rank),
            "alpha": int(req.lora_alpha),
            "dropout": float(req.dropout),
            "target_modules_lm": ["q_proj", "v_proj", "k_proj", "o_proj"],
            "target_modules_dit": ["q_proj", "v_proj", "k_proj", "o_proj"],
        },
    }

    if req.hf_model_id and req.hf_model_id.strip():
        config["hf_model_id"] = req.hf_model_id.strip()
    if req.distribute:
        config["distribute"] = True

    config_path = os.path.join(save_dir, "train_config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    cmd = [sys.executable, "scripts/train_voxcpm_finetune.py", "--config_path", config_path]

    training_log = f"Starting training...\nConfig saved to {config_path}\nOutput dir: {save_dir}\n"
    training_status = "running"

    def run_process():
        global training_process, training_log, training_status
        training_process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert training_process.stdout is not None
        for line in training_process.stdout:
            training_log += line
            if len(training_log) > 100000:
                training_log = training_log[-100000:]
        training_process.wait()
        training_status = "finished" if training_process.returncode == 0 else "failed"
        training_log += f"\nTraining finished with code {training_process.returncode}"

    threading.Thread(target=run_process, daemon=True).start()

    return {"message": "Training started!", "output_dir": f"lora/{timestamp}"}


@app.get("/api/lora/train/status")
async def get_training_status():
    return {"status": training_status, "log": training_log[-5000:]}


@app.post("/api/lora/train/stop")
async def stop_lora_training():
    global training_log, training_status
    if training_process is not None and training_process.poll() is None:
        training_process.terminate()
        training_log += "\nTraining terminated by user."
        training_status = "stopped"
        return {"message": "Training stopped."}
    return {"message": "No training running."}


@app.post("/api/lora/infer")
async def lora_inference(
    text: str = Form(...),
    lora_selection: str = Form("None"),
    pretrained_path: str = Form(default_pretrained_path),
    cfg_scale: float = Form(2.0),
    inference_steps: int = Form(10),
    seed: int = Form(-1),
    prompt_text: str = Form(""),
    reference_audio: UploadFile = File(None),
):
    try:
        lora_path = None
        if lora_selection and lora_selection != "None":
            lora_path = os.path.join("lora", lora_selection)

        model = get_or_load_model(
            pretrained_path=pretrained_path or default_pretrained_path,
            lora_path=lora_path,
        )

        if seed != -1:
            torch.manual_seed(seed)
            np.random.seed(seed)

        gen_kwargs = dict(
            text=text,
            cfg_value=cfg_scale,
            inference_timesteps=inference_steps,
            denoise=False,
        )

        if reference_audio:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="/tmp") as tmp:
                content = await reference_audio.read()
                tmp.write(content)
                ref_path = tmp.name

            actual_prompt_text = prompt_text.strip() if prompt_text.strip() else None
            if not actual_prompt_text:
                asr = get_or_load_asr()
                res = asr.generate(input=ref_path, language="auto", use_itn=True)
                actual_prompt_text = res[0]["text"].split("|>")[-1]

            gen_kwargs["prompt_wav_path"] = ref_path
            gen_kwargs["prompt_text"] = actual_prompt_text

        wav = model.generate(**gen_kwargs)
        sr = model.tts_model.sample_rate
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="/tmp")
        sf.write(tmp.name, wav, sr)
        return FileResponse(tmp.name, media_type="audio/wav", filename="lora_inference.wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/batch")
async def batch_synthesis(req: BatchRequest):
    try:
        lora_path = req.lora_path if req.lora_path and req.lora_path != "None" else None
        model = get_or_load_model(
            pretrained_path=req.pretrained_path or default_pretrained_path,
            lora_path=lora_path,
        )

        results = []
        for i, text in enumerate(req.texts):
            try:
                control = re.sub(r"[()（）]", "", req.control).strip()
                final_text = f"({control}){text}" if control else text
                wav = model.generate(
                    text=final_text,
                    cfg_value=req.cfg_value,
                    inference_timesteps=req.inference_timesteps,
                    normalize=req.normalize,
                    denoise=req.denoise,
                )
                sr = model.tts_model.sample_rate
                duration = len(wav) / sr
                results.append({"index": i, "status": "success", "duration": round(duration, 2)})
            except Exception as e:
                results.append({"index": i, "status": "failed", "error": str(e)})

        return {"results": results, "total": len(req.texts), "success": sum(1 for r in results if r["status"] == "success")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/validate")
async def validate_manifest(req: ValidateRequest):
    try:
        from voxcpm.training.validate import validate_manifest as vm, print_validation_report

        if not os.path.exists(req.manifest_path):
            raise HTTPException(status_code=400, detail=f"Manifest file not found: {req.manifest_path}")

        result = vm(
            manifest_path=req.manifest_path,
            sample_rate=req.sample_rate,
            max_samples=req.max_samples,
            verbose=req.verbose,
        )
        return {
            "is_valid": result.is_valid,
            "total_samples": result.total_samples,
            "valid_samples": result.valid_samples,
            "errors": result.errors[:50] if result.errors else [],
            "warnings": result.warnings[:50] if result.warnings else [],
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sample-rate/{pretrained_path:path}")
async def detect_sr(pretrained_path: str):
    sr = detect_sample_rate(pretrained_path)
    return {"sample_rate": sr}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8800)
