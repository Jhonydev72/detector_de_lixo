# Resultados dos testes sem voo

## CT06 (validação, modelo em uso)

Ambiente: {'data_execucao': '2026-12-06T21:29:52-03:00', 'python': '3.11.9', 'ultralytics': '8.4.135', 'torch': '2.5.1+cu121', 'gpu': 'NVIDIA GeForce RTX 2050'}

| Resolução | mAP@0,5 | mAP@0,5:0,95 | Precisão | Revocação | AP Saco de lixo | AP Garrafa PET | AP Latinha | AP Pneu |
|---|---|---|---|---|---|---|---|---|
| 640 px | 0.8334 | 0.6207 | 0.8004 | 0.8698 | 0.7926 | 0.8548 | 0.8906 | 0.7957 |
| 320 px | 0.7462 | 0.5249 | 0.796 | 0.7813 | 0.7568 | 0.797 | 0.8264 | 0.6049 |

Parâmetros: {'data': 'C:\\Users\\JoãoF\\Desktop\\drone\\resultados\\listas\\validacao_tcc.yaml', 'imgsz': 640, 'batch': 16, 'conf': 0.001, 'iou': 0.7, 'device': 0, 'plots': False, 'verbose': False}

## CT07 (tempo de inferência, uma imagem por vez)

30 repetições de 73 imagens. Ambiente: {'data_execucao': '2026-12-06T21:30:10-03:00', 'python': '3.11.9', 'ultralytics': '8.4.135', 'torch': '2.5.1+cu121', 'gpu': 'NVIDIA GeForce RTX 2050'}

| Resolução | Média (ms) | Desvio-padrão (ms) | Mínimo | Máximo |
|---|---|---|---|---|
| 640 px | 6.3 | 0.66 | 5.59 | 7.84 |
| 320 px | 6.58 | 0.27 | 6.17 | 7.15 |

## Verificação de quase duplicatas (dHash de 256 bits)

| Comparação | Imagens | Mínimo (bits) | Mediana (bits) | Até 30 bits |
|---|---|---|---|---|
| teste independente x treino | 238 | 62 | 95.0 | 0 |
| validacao x treino | 73 | 31 | 91 | 0 |

## Comparação das configurações no mesmo teste fixo

Divisão: {'fixo_treino': 404, 'fixo_validacao': 96, 'fixo_teste': 103}; datas do teste: ['19/10', '20/10']

| Configuração | mAP@0,5 treino | mAP@0,5 validação | mAP@0,5 teste fixo | Diferença treino-teste | mAP@0,5:0,95 teste | Minutos |
|---|---|---|---|---|---|---|
| 2a_iteracao_yolov8n | 0.988 | 0.8045 | 0.7228 | 0.2652 | 0.5645 | 7.8 |
| 3a_iteracao_yolov8s | 0.9863 | 0.8151 | 0.6897 | 0.2966 | 0.5302 | 14.0 |
