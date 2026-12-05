"""Treinamento da 2ª iteração: YOLOv8n com quatro classes (modelo em uso).

Classes: saco de lixo, garrafa PET, latinha e pneu. Gerou a execução
yolo_multiclasse_v1, em 10/10/2026, cujo best.pt é o usado pela API
(seção 3.2.2 do TCC).

Note:
    O caminho do data.yaml é absoluto e aponta para a máquina em que o
    treinamento foi feito; ajuste-o antes de executar.

Example:
    ::

        python treinar_modelo_atualizado.py
"""

from ultralytics import YOLO
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] - %(message)s")

def iniciar_treinamento_gpu():
    """Treina o YOLOv8n multiclasse por 50 épocas, com imagens de 640 pixels, na GPU 0.

    Parte dos pesos ``yolov8n.pt`` pré-treinados no conjunto COCO e usa o
    conjunto ``dataset_multiclasse`` (Tabela 1 do TCC).

    Returns:
        None: os pesos são gravados em
        ``modelos_tcc/yolo_multiclasse_v1*/weights/best.pt``.

    Raises:
        FileNotFoundError: se o ``data.yaml`` ou as pastas de imagens não
            existirem.
        ValueError: se não houver GPU CUDA disponível para ``device=0``.
    """
    logging.info("Carregando modelo base YOLOv8 Nano...")
    modelo = YOLO('yolov8n.pt') 

    logging.info("Iniciando treinamento multiclasse acelerado na RTX 2050 (GPU 0)...")
    
    resultados = modelo.train(
        # COLOQUE O CAMINHO ABSOLUTO DO SEU YAML AQUI
        data='C:/Users/JoãoF/Desktop/drone/dataset_multiclasse/data.yaml', 
        epochs=50,
        imgsz=640, 
        plots=True,
        device=0,
        # AS DUAS LINHAS ABAIXO PROTEGEM O SEU MODELO ANTIGO
        project='modelos_tcc',      # Cria uma pasta principal nova
        name='yolo_multiclasse_v1'  # Salva o best.pt isolado aqui dentro
    )
    
    logging.info("Treinamento finalizado! Pesos salvos na pasta 'modelos_tcc/yolo_multiclasse_v1/weights/best.pt'")

if __name__ == "__main__":
    iniciar_treinamento_gpu()