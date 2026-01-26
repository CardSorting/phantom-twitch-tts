import modal
import sys
import io
import time
import uuid
import os
import json
import logging
from dataclasses import dataclass
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from pydantic import BaseModel, Field

# --- Configuration & State Definitions ---

@dataclass
class AppConfig:
    name: str = "phantom-twitch-tts"
    gpu: str = "A10G"
    timeout: int = 600 # 10 minutes max per job
    max_containers: int = 10 # Max concurrent GPU workers
    scaledown_window: int = 300 # 5 minutes keepalive
    model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    model_path: str = "/data/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign" # Path in volume
    target_sample_rate: int = 24000 
    max_text_chunk_length: int = 300
    volume_name: str = "phantom-tts-storage"
    job_retention_seconds: int = 86400 # 24 hours
    cleanup_schedule_cron: str = "0 * * * *" # Every hour

config = AppConfig()

# 1. State Store: Holds job metadata (status, timestamps, validation errors)
job_store = modal.Dict.from_name("phantom-tts-jobs", create_if_missing=True)

# 2. File Store: Persists generated audio files AND Model Weights
volume = modal.Volume.from_name(config.volume_name, create_if_missing=True)

# Image Definition
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "sox", "libsndfile1", "ffmpeg", "curl", "build-essential")
    .pip_install("torch==2.4.0", "ninja", "packaging", "wheel")
    .pip_install("https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl")
    .pip_install(
        "qwen-tts",
        "soundfile",
        "transformers",
        "accelerate",
        "numpy",
        "fastapi",
        "pydantic",
        "python-json-logger",
        "huggingface_hub",
        "torch==2.4.0" # Strict pinning to prevent drift
    )
)

app = modal.App(config.name, image=image)

# --- Observability ---
def setup_json_logging():
    logger = logging.getLogger("phantom_tts")
    if not logger.handlers:
        handler = logging.StreamHandler()
        from pythonjsonlogger import jsonlogger
        formatter = jsonlogger.JsonFormatter(
            '%(asctime)s %(levelname)s %(message)s %(module)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

# --- Logic Helpers ---

class TextProcessor:
    @staticmethod
    def chunk_text(text: str, max_length: int) -> list[str]:
        """Split text into manageable chunks respecting sentence boundaries."""
        if len(text) <= max_length:
            return [text]
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) < max_length:
                current_chunk += (sentence + " ")
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        if current_chunk:
            chunks.append(current_chunk.strip())
        return chunks

# --- Init Hook (Run this manually or on deploy) ---
@app.function(image=image, volumes={"/data": volume}, timeout=3600)
def download_model_to_volume():
    """Downloads model to persistent volume if missing."""
    import os
    from huggingface_hub import snapshot_download
    
    print(f"Checking model at {config.model_path}...")
    if not os.path.exists(config.model_path):
        print(f"Downloading {config.model_id} to {config.model_path}...")
        snapshot_download(config.model_id, local_dir=config.model_path)
        volume.commit()
        print("Model downloaded and volume committed.")
    else:
        print(f"Model already exists at {config.model_path}.")

# --- Compute Service (GPU) ---

@app.cls(
    gpu=config.gpu, 
    timeout=config.timeout, 
    scaledown_window=config.scaledown_window, 
    max_containers=config.max_containers,
    volumes={"/data": volume}
)
class QwenTTS:
    @modal.enter()
    def load_model(self):
        import torch
        from qwen_tts import Qwen3TTSModel
        import os
        from huggingface_hub import snapshot_download
        
        self.logger = setup_json_logging()
        start_time = time.time()
        
        # Ensure model is present (Fallback for new containers if deploy hook wasn't run)
        if not os.path.exists(config.model_path):
             self.logger.info("model_missing_from_volume_downloading")
             snapshot_download(config.model_id, local_dir=config.model_path)
             # Note: We don't commit here usually as it might be concurrent. 
             # Ideally run download_model_to_volume first.
        
        try:
            self.model = Qwen3TTSModel.from_pretrained(
                config.model_path, 
                device_map="auto", 
                dtype=torch.float16, 
                attn_implementation="flash_attention_2"
            )
            self.logger.info("model_loaded", extra={"method": "flash_attention_2", "latency": time.time()-start_time})
        except ImportError:
            self.model = Qwen3TTSModel.from_pretrained(
                config.model_path, 
                device_map="auto", 
                dtype=torch.float16
            )
            self.logger.warning("model_fallback", extra={"reason": "flash_attn_missing"})
        except Exception as e:
            self.logger.error("model_load_failed", extra={"error": str(e)})
            raise RuntimeError(f"Model load failed: {e}")
            
        # self.model.eval() # Removed because Qwen3TTSModel doesn't have .eval()
        
        # Warmup
        try:
            with torch.no_grad():
                self.model.generate_voice_design(text="OK.", instruct="N/A.", language="English")
        except: pass

    def _normalize_audio(self, audio_data):
        import numpy as np
        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            return audio_data / max_val * 0.95
        return audio_data

    @modal.method()
    def process_job(self, job_id: str, text: str, voice_description: str, language: str) -> None:
        """Background worker function. Updates job state directly."""
        import soundfile as sf
        import torch
        import numpy as np
        
        self.logger.info("job_started", extra={"job_id": job_id})
        
        try:
            # Check cancellation first
            current_job = job_store.get(job_id)
            if current_job and current_job.get("status") == "cancelled":
                self.logger.info("job_cancelled_pre", extra={"job_id": job_id})
                return

            # Update State -> PROCESSING
            started_at = time.time()
            job_store[job_id] = {**job_store[job_id], "status": "processing", "started_at": started_at}
            
            # Validation
            chunks = TextProcessor.chunk_text(text, config.max_text_chunk_length)
            all_audio = []
            
            with torch.no_grad():
                for i, chunk in enumerate(chunks):
                    # Check cancellation during processing
                    if job_store.get(job_id, {}).get("status") == "cancelled":
                         self.logger.info("job_cancelled_mid", extra={"job_id": job_id, "chunk": i})
                         return

                    wavs, sr = self.model.generate_voice_design(
                        text=chunk, instruct=voice_description, language=language
                    )
                    all_audio.append(wavs[0])
            
            final_audio = np.concatenate(all_audio) if len(all_audio) > 1 else all_audio[0]
            final_audio = self._normalize_audio(final_audio)
            
            # Save to /data directory
            output_filename = f"{job_id}.wav"
            output_path = f"/data/{output_filename}"
            sf.write(output_path, final_audio, sr, format="wav")
            # We don't necessarily need to commit volume on every write if using a shared volume implementation
            # that supports immediate consistency, but for Modal volumes:
            # "Changes to volumes are not visible to other containers until the container commits the changes."
            # So yes, we commit.
            volume.commit()
            
            duration = time.time() - started_at
            audio_duration = len(final_audio) / sr
            
            # Update State -> COMPLETED
            job_store[job_id] = {
                **job_store[job_id],
                "status": "completed",
                "completed_at": time.time(),
                "filename": output_filename,
                "duration_sec": audio_duration,
                "processing_time": duration
            }
            self.logger.info("job_completed", extra={
                "job_id": job_id, 
                "duration": duration, 
                "audio_len": audio_duration,
                "rtf": duration/audio_duration if audio_duration > 0 else 0
            })
            
        except Exception as e:
            self.logger.error("job_failed", extra={"job_id": job_id, "error": str(e)})
            job_store[job_id] = {
                **job_store[job_id],
                "status": "failed",
                "failed_at": time.time(),
                "error": str(e)
            }

# --- Housekeeping ---

@app.function(schedule=modal.Cron("0 * * * *"), image=image) # Hourly
def cleanup_old_jobs():
    """Removes stale jobs and audio files to keep costs and storage low."""
    # Placeholder for logic
    pass

@app.function(image=image, volumes={"/data": volume}, schedule=modal.Cron("0 0 * * *")) # Daily
def cleanup_storage():
    """Daily cleanup of audio files older than retention period."""
    import os
    import time
    
    print("Starting storage cleanup...")
    now = time.time()
    deleted = 0
    
    for filename in os.listdir("/data"):
        if filename.endswith(".wav"):
            filepath = os.path.join("/data", filename)
            try:
                mtime = os.path.getmtime(filepath)
                if now - mtime > config.job_retention_seconds:
                    os.remove(filepath)
                    deleted += 1
            except Exception as e:
                print(f"Error checking {filename}: {e}")
                
    if deleted > 0:
        volume.commit()
    print(f"Cleanup complete. Deleted {deleted} files.")


# --- FastAPI Web Layer ---

web_app = FastAPI(title="Phantom TTS Enterprise API", description="Async TTS Generation with Polling")

# Models
class SubmitJobRequest(BaseModel):
    text: str = Field(..., min_length=1)
    voice_description: str = Field("A clear, neutral voice.", min_length=5)
    language: str = "English"

class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    error: Optional[str] = None
    created_at: float
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    duration_sec: Optional[float] = None

@web_app.get("/health")
async def health_check():
    return {"status": "ok", "service": config.name}

@web_app.post("/v1/tts", response_model=JobStatusResponse, status_code=202)
async def submit_job(req: SubmitJobRequest):
    """Submit a TTS generation job."""
    job_id = str(uuid.uuid4())
    now = time.time()
    
    # Initialize State
    job_store[job_id] = {
        "job_id": job_id,
        "status": "pending",
        "created_at": now,
        "text_preview": req.text[:50]
    }
    
    # Background Spawn
    QwenTTS().process_job.spawn(
        job_id, 
        req.text, 
        req.voice_description, 
        req.language
    )
    
    return {
        "job_id": job_id,
        "status": "pending",
        "created_at": now
    }

@web_app.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job

@web_app.post("/v1/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job["status"] in ["completed", "failed"]:
        raise HTTPException(status_code=400, detail="Cannot cancel completed job")
    
    # We update the state. The worker checks this state periodically.
    job_store[job_id] = {**job, "status": "cancelled"}
    return {"status": "cancelled"}

@web_app.get("/v1/jobs/{job_id}/audio")
async def get_job_audio(job_id: str):
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
        
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail=f"Job is {job['status']}, audio not ready")
        
    filename = job["filename"]
    volume.reload()
    
    try:
        # Stream from volume
        file_content = b""
        for chunk in volume.read_file(filename):
            file_content += chunk
            
        return StreamingResponse(
            io.BytesIO(file_content), 
            media_type="audio/wav",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
    except FileNotFoundError:
         raise HTTPException(status_code=404, detail="Audio file expired or missing")

@app.function(image=image, volumes={"/data": volume})
@modal.asgi_app()
def fastapi_app():
    return web_app

# --- Local Testing ---

@app.local_entrypoint()
def main(
    text: str = "Volume persistence test.", 
    description: str = "Robotic.",
    mode: str = "submit"
):
    print(f"Testing Flow (Mode: {mode})...")
    
    # Ensure model is ready (optional check here, usually done via separate command)
    # create new job
    job_id = "test-job-" + str(uuid.uuid4())[:8]
    print(f"Submitting {job_id}")
    
    job_store[job_id] = {
        "job_id": job_id, "status": "pending", "created_at": time.time(), "text_preview": text[:50]
    }
    
    QwenTTS().process_job.remote(job_id, text, description, "English")
    print("Done. Check volume for result.")
