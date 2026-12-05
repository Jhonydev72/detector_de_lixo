"""Treinamento da 1ª iteração do modelo: YOLOv8n com uma classe (saco_lixo).

Gerou a execução train-6, em 30/08/2026 (seção 3.2.2 do TCC).

Example:
    Na pasta que contém o data.yaml::

        python treinar_modelo.py
"""

from ultralytics import YOLO
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")

def iniciar_treinamento_gpu():
    """Treina o YOLOv8n por 50 épocas, com imagens de 640 pixels, na GPU 0.

    Parte dos pesos ``yolov8n.pt`` pré-treinados no conjunto COCO e usa o
    arquivo ``data.yaml`` da pasta atual.

    Returns:
        None: os pesos são gravados em ``runs/detect/train*/weights/best.pt``.

    Raises:
        FileNotFoundError: se o ``data.yaml`` ou as pastas de imagens não
            existirem.
        ValueError: se não houver GPU CUDA disponível para ``device=0``.
    """
    logging.info("Carregando modelo base YOLOv8 Nano...")
    modelo = YOLO('yolov8n.pt') 

    logging.info("Iniciando treinamento acelerado na RTX 2050 (GPU 0)...")
    
    # O parâmetro device=0 força o uso exclusivo da sua placa NVIDIA
    resultados = modelo.train(
        data='data.yaml',
        epochs=50,
        imgsz=640,
        plots=True,
        device=0  
    )
    
    logging.info("Treinamento finalizado! Pesos salvos em 'runs/detect/train/weights/best.pt'")

if __name__ == "__main__":
    iniciar_treinamento_gpu()