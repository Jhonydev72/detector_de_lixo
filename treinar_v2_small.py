"""Treinamento da 3ª iteração: YOLOv8s com o conjunto ampliado (603 imagens).

Gerou a execução yolo_v2_small, em 27/10/2026, com parada antecipada na
época 75 (seções 3.2.2 e 4.8 do TCC). Este modelo não substituiu o da
2ª iteração na API.

Note:
    O caminho do data_v2.yaml é absoluto e aponta para a máquina em que o
    treinamento foi feito; ajuste-o antes de executar.

Example:
    ::

        python treinar_v2_small.py
"""

from ultralytics import YOLO
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] - %(message)s")

def iniciar_treinamento_v2():
    """Treina o YOLOv8s por até 150 épocas, com parada antecipada, na GPU 0.

    Parte dos pesos ``yolov8s.pt`` pré-treinados no conjunto COCO, usa imagens de
    640 pixels e interrompe o treinamento após 30 épocas sem melhora
    (``patience=30``).

    Returns:
        None: os pesos são gravados em ``modelos_tcc/yolo_v2_small*/weights/``.

    Raises:
        FileNotFoundError: se o ``data_v2.yaml`` ou as pastas de imagens não
            existirem.
        ValueError: se não houver GPU CUDA disponível para ``device=0``.
    """
    logging.info("Carregando modelo base YOLOv8 Small (melhor para distorções em 720p)...")
    modelo = YOLO('yolov8s.pt') 

    logging.info("Iniciando Treinamento V2 na RTX 2050 (GPU 0)...")
    
    resultados = modelo.train(
        data='C:/Users/JoãoF/Desktop/drone/dataset_multiclasse_v2/data_v2.yaml', 
        epochs=150,           # Aumentado para o modelo aprender mais detalhes
        imgsz=640,            # Resolução alta preservada
        device=0,             # Força o uso da NVIDIA
        patience=30,          # Proteção: para o treino se a precisão não subir por 30 épocas
        project='modelos_tcc',      
        name='yolo_v2_small'  # Pasta nova para salvar o best.pt atualizado
    )
    
    logging.info("Treinamento V2 finalizado! Pesos salvos em 'runs/detect/modelos_tcc/yolo_v2_small/weights/best.pt'")

if __name__ == "__main__":
    iniciar_treinamento_v2()