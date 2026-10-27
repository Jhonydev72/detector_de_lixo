from ultralytics import YOLO
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] - %(message)s")

def iniciar_treinamento_v2():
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