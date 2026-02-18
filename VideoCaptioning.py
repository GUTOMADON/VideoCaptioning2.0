import cv2
import torch
import requests
import numpy as np
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# ============================
# Configurações
# ============================

VIDEO_URL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/car-detection.mp4"
VIDEO_PATH = "video.mp4"
CHUNK_SIZE = 12

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Dispositivo: {device}")

# ============================
# Download do vídeo
# ============================

def download_video(url, save_path):
    print("Baixando vídeo...")
    r = requests.get(url, stream=True)
    with open(save_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    print("Download concluído.\n")

download_video(VIDEO_URL, VIDEO_PATH)

# ============================
# Carregar Modelo VLM
# ============================

print("Carregando modelo BLIP...")

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)

# ============================
# Funções
# ============================

def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()
    return frames


def split_chunks(frames, chunk_size):
    return [frames[i:i + chunk_size] for i in range(0, len(frames), chunk_size)]


def summarize_chunk(chunk):
    mid_frame = chunk[len(chunk) // 2]
    image = Image.fromarray(mid_frame)

    inputs = processor(image, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=40)

    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption


def detect_anomaly(description):
    keywords = [
        "crash", "accident", "collision", "fire", "smoke",
        "explosion", "fall", "fight", "emergency", "danger"
    ]

    return any(word in description.lower() for word in keywords)


# ============================
# Pipeline Principal
# ============================

frames = extract_frames(VIDEO_PATH)
chunks = split_chunks(frames, CHUNK_SIZE)

print(f"Total de frames: {len(frames)}")
print(f"Total de chunks: {len(chunks)}\n")

for i, chunk in enumerate(chunks):
    description = summarize_chunk(chunk)
    anomaly = detect_anomaly(description)

    print(f"Chunk {i+1}:")
    print(f"Descrição: {description}")
    print(f"Anomalia: {'SIM' if anomaly else 'NÃO'}\n")
