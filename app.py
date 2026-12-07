import io
import numpy as np
import librosa
import soundfile as sf
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# === KONFIGURASI AUDIO (100% IDENTIK DENGAN COLAB) ===
SR = 16000
DURATION = 1.5
TARGET_LEN = int(SR * DURATION)  # 24000 sampel
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512
LABEL_NAMES = ["Healthy", "Unhealthy", "Background_Noise"]

app = FastAPI(title="Smart Kandang Broiler - Audio Disease Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Muat model ONNX sekali saat server menyala
session = ort.InferenceSession("chicken_audio.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

def audio_to_mel(y: np.ndarray) -> np.ndarray:
    """Preprocessing identik dengan Colab -> output shape (1, 1, 64, 47)."""
    if len(y) < TARGET_LEN:
        y = np.pad(y, (0, TARGET_LEN - len(y)), mode="constant")
    else:
        y = y[:TARGET_LEN]

    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, fmin=50, fmax=8000
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_norm = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
    return mel_norm.astype(np.float32)[np.newaxis, np.newaxis, ...]

def run_inference(y: np.ndarray) -> dict:
    mel_input = audio_to_mel(y)
    logits = session.run(None, {input_name: mel_input})[0][0]
    # Softmax untuk mengubah logits menjadi probabilitas 0.0 - 1.0
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)
    pred_idx = int(np.argmax(probs))
    return {
        "label": LABEL_NAMES[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": {
            LABEL_NAMES[i]: round(float(probs[i]), 4) for i in range(len(LABEL_NAMES))
        }
    }

@app.get("/")
def health_check():
    return {"status": "ok", "model": "chicken_audio.onnx"}

@app.post("/predict")
async def predict_wav(file: UploadFile = File(...)):
    """Endpoint untuk file audio (.wav) dari Streamlit / testing."""
    try:
        raw_bytes = await file.read()
        y, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if orig_sr != SR:
            y = librosa.resample(y, orig_sr=orig_sr, target_sr=SR)
        return run_inference(y)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal memproses audio: {e}")

@app.post("/predict-raw")
async def predict_raw_pcm(request: Request):
    """Endpoint untuk raw 16-bit PCM mono 16kHz dari ESP32 + INMP441."""
    raw_bytes = await request.body()
    if len(raw_bytes) < 2:
        raise HTTPException(status_code=400, detail="Payload audio kosong")
    # Konversi int16 PCM (-32768..32767) ke float32 (-1.0..1.0)
    pcm_int16 = np.frombuffer(raw_bytes, dtype=np.int16)
    y = pcm_int16.astype(np.float32) / 32768.0
    return run_inference(y)