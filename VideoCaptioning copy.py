# ============================================================
# Sistema de Detecção de Anomalias em Tráfego com VLM (BLIP)
# Dataset: Traffic Anomaly Dataset (TAD) via KaggleHub
# ============================================================
# Instalar dependências:
#   pip install kagglehub[pandas-datasets] opencv-python torch transformers pillow
# ============================================================

import os
import cv2
import torch
import numpy as np
import kagglehub
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# ============================================================
# Configurações
# ============================================================

CHUNK_SIZE = 15          # Frames por chunk (entre 10 e 20)
MAX_VIDEOS = 5           # Número máximo de vídeos a processar (None = todos)
SAMPLE_EVERY_N = 2       # Processar 1 a cada N frames (reduz carga computacional)

ANOMALY_KEYWORDS = [
    "crash", "accident", "collision", "fire", "smoke",
    "explosion", "fall", "fight", "emergency", "danger",
    "pedestrian", "wrong way", "stopped", "obstacle",
    "debris", "flood", "blocked", "incident"
]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Dispositivo: {device}\n")

# ============================================================
# Carregamento do Dataset TAD
# ============================================================

def load_tad_dataset():
    """Baixa o Traffic Anomaly Dataset via KaggleHub e retorna o caminho local."""
    print("📦 Baixando Traffic Anomaly Dataset (TAD)...")
    dataset_path = kagglehub.dataset_download("nikanvasei/traffic-anomaly-dataset-tad")
    print(f"   → Dataset salvo em: {dataset_path}\n")

    # Lista todos os arquivos disponíveis
    all_files = []
    for root, dirs, files in os.walk(dataset_path):
        for f in files:
            all_files.append(os.path.join(root, f))

    print(f"   → {len(all_files)} arquivo(s) encontrado(s) no dataset.")
    # Mostra os primeiros 10 para referência
    for f in all_files[:10]:
        print(f"     {f}")
    if len(all_files) > 10:
        print(f"     ... e mais {len(all_files) - 10} arquivo(s).")
    print()
    return dataset_path


def get_video_paths_from_dataset():
    """
    Baixa o dataset e retorna os caminhos dos arquivos de vídeo (.mp4, .avi).
    KaggleHub faz cache automático dos arquivos.
    """
    print("🔽 Baixando arquivos do dataset (cache automático)...")
    dataset_path = kagglehub.dataset_download("nikanvasei/traffic-anomaly-dataset-tad")
    print(f"   → Dataset salvo em: {dataset_path}\n")

    video_extensions = (".mp4", ".avi", ".mov", ".mkv")
    video_files = []

    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(video_extensions):
                video_files.append(os.path.join(root, file))

    print(f"   → {len(video_files)} vídeo(s) encontrado(s).\n")
    return video_files

# ============================================================
# Carregamento do Modelo VLM (BLIP)
# ============================================================

def load_blip_model():
    """Carrega o modelo BLIP para geração de legendas de imagens."""
    print("🤖 Carregando modelo BLIP (Salesforce/blip-image-captioning-base)...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(device)
    print("   → Modelo carregado com sucesso.\n")
    return processor, model

# ============================================================
# Funções de Processamento de Vídeo
# ============================================================

def extract_frames(video_path, sample_every_n=1):
    """
    Extrai frames de um vídeo.
    sample_every_n: processa 1 frame a cada N (default=1 = todos os frames).
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % sample_every_n == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        count += 1

    cap.release()
    return frames


def split_into_chunks(frames, chunk_size):
    """Divide a lista de frames em chunks de tamanho fixo."""
    return [frames[i:i + chunk_size] for i in range(0, len(frames), chunk_size)]


def describe_chunk(chunk, processor, model):
    """
    Analisa múltiplos frames do chunk para maior robustez.
    Usa frame inicial, central e final.
    """
    frames_to_analyze = [
        chunk[0],                      # Primeiro frame
        chunk[len(chunk) // 2],        # Frame central
        chunk[-1]                      # Último frame
    ]

    descriptions = []
    text_prompt = "a traffic camera showing"

    for frame in frames_to_analyze:
        image = Image.fromarray(frame)
        inputs = processor(image, text_prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=50)

        desc = processor.decode(output[0], skip_special_tokens=True)
        descriptions.append(desc)

    # Combina descrições
    combined = " | ".join(descriptions)
    return combined


def detect_anomaly(description):
    """
    Verifica se a descrição contém palavras-chave associadas a anomalias.
    Retorna True se detectar algo fora do padrão.
    """
    desc_lower = description.lower()
    found_keywords = [kw for kw in ANOMALY_KEYWORDS if kw in desc_lower]
    return len(found_keywords) > 0, found_keywords

# ============================================================
# Pipeline Principal
# ============================================================

def process_video(video_path, processor, model, video_index):
    """Executa o pipeline completo de análise para um único vídeo."""
    video_name = os.path.basename(video_path)
    print(f"{'='*60}")
    print(f"🎬 Vídeo {video_index}: {video_name}")
    print(f"{'='*60}")

    # Extração de frames
    frames = extract_frames(video_path, sample_every_n=SAMPLE_EVERY_N)

    if len(frames) == 0:
        print("   ⚠️  Nenhum frame extraído. Pulando vídeo.\n")
        return

    chunks = split_into_chunks(frames, CHUNK_SIZE)
    print(f"   Frames extraídos : {len(frames)}")
    print(f"   Chunks gerados   : {len(chunks)}")
    print(f"   Frames/chunk     : {CHUNK_SIZE}\n")

    anomaly_count = 0

    for i, chunk in enumerate(chunks):
        description = describe_chunk(chunk, processor, model)
        is_anomaly, found_keywords = detect_anomaly(description)

        status = "🚨 ANOMALIA" if is_anomaly else "✅ Normal"
        if is_anomaly:
            anomaly_count += 1

        parts = description.split(" | ")
        labels = ["Início", "Centro", "Fim  "]

        print(f"  Chunk {i+1:02d}/{len(chunks):02d} | {status}")
        for label, part in zip(labels, parts):
            print(f"    [{label}] {part}")
        if is_anomaly:
            print(f"  ⚠️  Palavras-chave: {found_keywords}")
        print()

    # Resumo do vídeo
    print(f"  📊 Resumo: {anomaly_count}/{len(chunks)} chunks com anomalia detectada.\n")
    return {
        "video": video_name,
        "total_chunks": len(chunks),
        "anomaly_chunks": anomaly_count
    }


def main():
    print("=" * 60)
    print("  SISTEMA DE DETECÇÃO DE ANOMALIAS EM TRÁFEGO - VLM/BLIP")
    print("  Dataset: Traffic Anomaly Dataset (TAD)")
    print("=" * 60 + "\n")

    # 1. Baixar dataset e listar arquivos
    dataset_path = load_tad_dataset()

    # 2. Obter caminhos dos vídeos
    video_paths = get_video_paths_from_dataset()

    if not video_paths:
        print("❌ Nenhum vídeo encontrado no dataset.")
        print("   Tentando processar como dataset de imagens...\n")
        process_image_dataset_fallback(dataset_path)
        return

    # Limitar número de vídeos (para testes)
    if MAX_VIDEOS is not None:
        video_paths = video_paths[:MAX_VIDEOS]
        print(f"ℹ️  Processando os primeiros {MAX_VIDEOS} vídeo(s).\n")

    # 3. Carregar modelo VLM
    processor, model = load_blip_model()

    # 4. Processar cada vídeo
    results = []
    for idx, video_path in enumerate(video_paths, start=1):
        result = process_video(video_path, processor, model, idx)
        if result:
            results.append(result)

    # 5. Relatório final
    print("\n" + "=" * 60)
    print("  RELATÓRIO FINAL")
    print("=" * 60)
    for r in results:
        pct = (r["anomaly_chunks"] / r["total_chunks"] * 100) if r["total_chunks"] > 0 else 0
        print(f"  {r['video']}: {r['anomaly_chunks']}/{r['total_chunks']} chunks anômalos ({pct:.1f}%)")
    print("=" * 60)


def process_image_dataset_fallback(dataset_path):
    """
    Fallback: processa imagens diretamente da pasta do dataset
    caso não existam arquivos de vídeo.
    """
    print("🔄 Processando imagens do dataset como fallback...\n")

    image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    image_paths = []

    for root, dirs, files in os.walk(dataset_path):
        for f in files:
            if f.lower().endswith(image_extensions):
                image_paths.append(os.path.join(root, f))

    if not image_paths:
        print("   ❌ Nenhuma imagem encontrada. Verifique o conteúdo do dataset.")
        return

    print(f"   → {len(image_paths)} imagem(ns) encontrada(s).")
    processor, model = load_blip_model()

    chunks = [image_paths[i:i + CHUNK_SIZE] for i in range(0, len(image_paths), CHUNK_SIZE)]
    print(f"   → {len(chunks)} chunk(s) de {CHUNK_SIZE} frames.\n")

    anomaly_count = 0
    for i, chunk in enumerate(chunks):
        mid_path = chunk[len(chunk) // 2]
        try:
            image = Image.open(mid_path).convert("RGB")
        except Exception as e:
            print(f"  Chunk {i+1}: ⚠️  Erro ao abrir imagem: {e}\n")
            continue

        frames_to_check = []
        for p in [chunk[0], chunk[len(chunk) // 2], chunk[-1]]:
            try:
                frames_to_check.append(np.array(Image.open(p).convert("RGB")))
            except:
                pass

        if not frames_to_check:
            continue

        text_prompt = "a traffic camera showing"
        descriptions = []
        for frame in frames_to_check:
            img = Image.fromarray(frame)
            inputs = processor(img, text_prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=50)
            descriptions.append(processor.decode(output[0], skip_special_tokens=True))

        combined = " | ".join(descriptions)
        is_anomaly, found_keywords = detect_anomaly(combined)
        if is_anomaly:
            anomaly_count += 1

        labels = ["Início", "Centro", "Fim  "]
        status = "🚨 ANOMALIA" if is_anomaly else "✅ Normal"
        print(f"  Chunk {i+1:02d}/{len(chunks):02d} | {status}")
        for label, desc in zip(labels, descriptions):
            print(f"    [{label}] {desc}")
        if is_anomaly:
            print(f"  ⚠️  Palavras-chave: {found_keywords}")
        print()

    print(f"\n📊 Total: {anomaly_count}/{len(chunks)} chunks com anomalia detectada.")


if __name__ == "__main__":
    main()