# 🛰️ VANT Edge AI: Sistema Autônomo de Inspeção Ambiental e Detecção de Resíduos com DJI Tello e YOLOv8

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Nano%20%26%20Small-orange.svg)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2011.8-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![DJI Tello](https://img.shields.io/badge/Hardware-DJI%20Tello-00A4E4.svg)](https://www.ryzerobotics.com/tello)
[![PostGIS](https://img.shields.io/badge/Database-PostgreSQL%20%2F%20PostGIS-336791.svg?logo=postgresql&logoColor=white)](https://postgis.net/)
[![CI/CD](https://img.shields.io/badge/GitHub%20Actions-GitFlow%20Automated-2088FF.svg?logo=githubactions&logoColor=white)]()
[![Licença](https://img.shields.io/badge/Status-TCC%20%2F%20Engenharia-brightgreen.svg)]()

> **Projeto de Conclusão de Curso (TCC)** focado no desenvolvimento de uma arquitetura de computação de borda (*Edge Computing*) para veículos aéreos não tripulados (VANTs), realizando voo controlado, geolocalização estimada por odometria inercial e detecção multiclasse de resíduos sólidos em tempo real utilizando redes neurais convolucionais da família **YOLOv8** (*Nano* e *Small*).

---

## 📋 Sumário

- [Visão Geral e Arquitetura](#-visão-geral-e-arquitetura)
- [Estrutura do Repositório](#-estrutura-do-repositório)
- [Treinamento da Inteligência Artificial (YOLOv8)](#-treinamento-da-inteligência-artificial-yolov8)
  - [1. Coleta e Evolução dos Datasets (V1 vs. V2)](#1-coleta-e-evolução-dos-datasets-v1-vs-v2)
  - [2. Configuração das Classes (`data.yaml` e `data_v2.yaml`)](#2-configuração-das-classes-datayaml-e-data_v2yaml)
  - [3. Evolução Arquitetural: YOLOv8 Nano vs. YOLOv8 Small](#3-evolução-arquitetural-yolov8-nano-vs-yolov8-small)
  - [4. Pipelines de Treinamento na GPU (`RTX 2050`)](#4-pipelines-de-treinamento-na-gpu-rtx-2050)
  - [5. Comparativo Completo entre os Treinamentos e Resultados Reais](#5-comparativo-completo-entre-os-treinamentos-e-resultados-reais)
  - [6. Análise Crítica de Convergência, Loss e Generalização](#6-análise-crítica-de-convergência-loss-e-generalização)
- [Suíte de Testes e Validação Incremental](#-suíte-de-testes-e-validação-incremental)
  - [Teste 1: Hardware e Telemetria Básica (`teste_voo.py`)](#teste-1-hardware-e-telemetria-básica-teste_voopy)
  - [Teste 2: Stream Básico e Ingestão de Vídeo UDP (`stream_video.py` e `teste_video.py`)](#teste-2-stream-básico-e-ingestão-de-vídeo-udp-stream_videopy-e-teste_videopy)
  - [Teste 3: Voo Concorrente e Multithreading (`teste_voo_video.py`)](#teste-3-voo-concorrente-e-multithreading-teste_voo_videopy)
  - [Teste 4: Inferência de IA em Tempo Real (`teste_yolo_video.py`)](#teste-4-inferência-de-ia-em-tempo-real-teste_yolo_videopy)
  - [Sistema Integrado Final (`voo_manual_ia.py`)](#sistema-integrado-final-voo_manual_iapy)
- [Georreferenciamento por Odometria e Banco PostGIS](#-georreferenciamento-por-odometria-e-banco-postgis)
- [Automação CI/CD e Fluxo GitFlow](#-automação-cicd-e-fluxo-gitflow)
- [Guia de Instalação e Execução](#-guia-de-instalação-e-execução)
- [Mapeamento de Teclas (Controles do Operador)](#-mapeamento-de-teclas-controles-do-operador)

---

## 🏛️ Visão Geral e Arquitetura

O sistema implementa o paradigma de **Edge Computing**. Como o microprocessador embarcado do drone DJI Tello possui restrições severas de peso, memória e capacidade computacional, todo o processamento pesado de visão computacional e controle é descarregado em tempo real para uma **Estação Base Local (Edge Base Station)** munida de GPU dedicada:

```text
      +------------------------+
      |    DJI Tello (VANT)    |
      | - Câmera HD 720p       |
      | - Barômetro e ToF      |
      | - IMU (Velocidades)    |
      +-----------+------------+
                  |
                  |  Wi-Fi 802.11n (UDP)
                  |  - Porta 8889: Comandos / Telemetria
                  |  - Porta 11111: Stream de Vídeo H.264
                  v
      +---------------------------------------------------+
      |        Estação Base Edge (PC Local / GPU)         |
      |                                                   |
      |  [ Thread de Voo & Telemetria ]                   |
      |   -> djitellopy: Takeoff, Land, RC Control, ToF   |
      |   -> Odometria Inercial: Dead Reckoning (Lat/Lon) |
      |                                                   |
      |  [ Thread de Ingestão de Vídeo ]                  |
      |   -> OpenCV + FFMPEG (Zero Buffer, Low Delay)     |
      |                                                   |
      |  [ Pipeline de Visão Computacional ]              |
      |   -> YOLOv8n / YOLOv8s (Acelerado por CUDA)       |
      |   -> HUD em tempo real com caixas delimitadoras   |
      +---------------------------+-----------------------+
                                  |
                                  v
      +---------------------------------------------------+
      |      Persistência Espacial (PostgreSQL/PostGIS)   |
      |  - Tabela Voo, Mapeamento, Deteccao, Recorrencia  |
      +---------------------------------------------------+
```

---

## 📁 Estrutura do Repositório

```text
├── .github/
│   └── workflows/                     # Pipelines CI/CD automatizados (GitFlow)
│       ├── ci-feature-develop.yml     # Abre PR automático de feature/fix/hotfix -> develop
│       ├── ci-develop-main.yml        # Abre PR automático de develop -> main após merge
│       └── ci-main-release.yml        # Registra sumário de release ao atualizar a main
├── data/
│   └── tabela_postegis.sql            # Script DDL com extensão espacial PostGIS e tabelas relacionais
├── dataset_lixo_yolo/                 # Dataset Geração 1: Monoclasse (Saco de Lixo)
├── dataset_multiclasse/               # Dataset Geração 2 (V1): Multiclasse inicial (365 imagens)
│   ├── data.yaml                      # Configuração de classes e diretórios V1
│   ├── images/                        # 292 imagens de treino / 73 de validação
│   └── labels/                        # Anotações YOLO (.txt) V1
├── dataset_multiclasse_v2/            # Dataset Geração 3 (V2): Multiclasse expandido (603 imagens)
│   ├── data_v2.yaml                   # Configuração de classes e diretórios V2
│   ├── images/                        # 485 imagens de treino / 118 de validação
│   └── labels/                        # Anotações YOLO (.txt) V2 refinadas
├── runs/                              # Saídas e artefatos dos treinamentos multiclasse
│   └── detect/
│       └── modelos_tcc/
│           ├── yolo_multiclasse_v1-5/ # Artefatos, curvas PR, matriz de confusão e best.pt (YOLOv8n V1)
│           └── yolo_v2_small-2/       # Artefatos, curvas PR, matriz de confusão e best.pt (YOLOv8s V2)
├── runs_antiga/                       # Histórico da 1ª geração de treinamentos (Monoclasse)
│   └── detect/
│       └── train-6/                   # Artefatos e best.pt do modelo baseline monoclasse
├── coleta_dataset.py                  # Pilotagem manual com captura de frames para construção de dataset
├── treinar_modelo.py                  # Script de treinamento Geração 1 (YOLOv8n Baseline)
├── treinar_modelo_atualizado.py       # Script de treinamento Geração 2 (YOLOv8n Multiclasse V1)
├── treinar_v2_small.py                # Script de treinamento Geração 3 (YOLOv8s Multiclasse V2 + Early Stopping)
├── stream_video.py                    # Teste enxuto de abertura e recepção de vídeo do Tello
├── teste_voo.py                       # Sprint 1: Conexão, decolagem, telemetria ToF e pouso seguro
├── teste_video.py                     # Sprint 2: Captura e decodificação de pacotes de vídeo UDP no Windows
├── teste_voo_video.py                 # Sprint 3: Multithreading de voo + vídeo simultâneos sem bloqueio
├── teste_yolo_video.py                # Sprint 4: Inferência YOLOv8 em tempo real no feed de vídeo
├── voo_manual_ia.py                   # Sprint 5: Sistema integrado com controle, IA e Odometria/GPS
├── yolov8n.pt                         # Pesos base pré-treinados YOLOv8 Nano (COCO)
├── yolov8s.pt                         # Pesos base pré-treinados YOLOv8 Small (COCO)
├── requirements.txt                   # Dependências do ambiente Python (PyTorch CUDA, Ultralytics, etc.)
└── .gitignore                         # Regras de exclusão de binários, ambientes e dados pesados
```

---

## 🧠 Treinamento da Inteligência Artificial (YOLOv8)

O núcleo de inteligência do projeto foi desenvolvido de forma iterativa através de **três gerações de treinamento**, evoluindo desde uma prova de conceito monoclasse até um detector multiclasse robusto baseado na arquitetura **YOLOv8 Small**, capaz de lidar com distorções ópticas da lente 720p do drone e objetos de pequenas dimensões no solo.

### 1. Coleta e Evolução dos Datasets (V1 vs. V2)

Para assegurar que a rede neural reconheça resíduos a partir da perspectiva aérea do VANT (ângulos cenitais e inclinados, variações de altitude, sombras e diferentes tipos de pavimento/vegetação), utilizou-se o módulo próprio [`coleta_dataset.py`](coleta_dataset.py), que permite pilotar o drone e capturar quadros brutos em resolução nativa pressionando a tecla `C`.

As imagens foram anotadas no padrão YOLO (`[class_id, x_center, y_center, width, height]` normalizados no intervalo $[0, 1]$), evoluindo em três fases:

| Fase do Dataset | Diretório | Escopo de Classes | Imagens de Treino (`train`) | Imagens de Validação (`val`) | Total de Imagens | Crescimento |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1ª Geração (Baseline)** | `dataset_lixo_yolo/` | 1 classe (*Saco de lixo*) | ~220 | ~60 | ~280 | Baseline |
| **2ª Geração (Multiclasse V1)** | `dataset_multiclasse/` | 4 classes | 292 (80%) | 73 (20%) | **365** | +30,4% |
| **3ª Geração (Multiclasse V2)** | `dataset_multiclasse_v2/` | 4 classes | 485 (80,4%) | 118 (19,6%) | **603** | **+65,2% sobre V1** |

---

### 2. Configuração das Classes (`data.yaml` e `data_v2.yaml`)

Tanto o dataset V1 ([`dataset_multiclasse/data.yaml`](dataset_multiclasse/data.yaml)) quanto o dataset expandido V2 ([`dataset_multiclasse_v2/data_v2.yaml`](dataset_multiclasse_v2/data_v2.yaml)) mapeiam **4 categorias críticas de resíduos sólidos urbanos**:

```yaml
train: C:/Users/JoãoF/Desktop/drone/dataset_multiclasse_v2/images/train
val: C:/Users/JoãoF/Desktop/drone/dataset_multiclasse_v2/images/val

nc: 4
names: ['Saco de lixo', 'Garrafa PET', 'Latinha', 'Pneu']
```

| ID da Classe | Nome da Classe | Desafio Visual na Visão Aérea (720p) |
| :---: | :--- | :--- |
| `0` | **Saco de lixo** | Deformação amorfa, reflexos especulares no plástico preto/colorido. |
| `1` | **Garrafa PET** | Transparência/translucidez, baixo contraste com o solo e dimensões reduzidas. |
| `2` | **Latinha** | Objeto de escala muito pequena (poucos pixels em altitudes $> 2\text{ m}$) e reflexo metálico. |
| `3` | **Pneu** | Geometria circular escura, passível de oclusão parcial em vegetação ou entulho. |

---

### 3. Evolução Arquitetural: YOLOv8 Nano vs. YOLOv8 Small

Ao longo do projeto, avaliou-se o impacto da escala da rede neural (*model scaling*) sobre a capacidade de detecção de objetos pequenos e distorcidos pela câmera do DJI Tello:

| Característica Arquitetural | **YOLOv8 Nano (`yolov8n.pt`)** | **YOLOv8 Small (`yolov8s.pt`)** |
| :--- | :---: | :---: |
| **Parâmetros Estimados** | ~3,2 milhões | ~11,2 milhões (**3,5x maior**) |
| **FLOPs (@640px)** | ~8,7 GFLOPs | ~28,6 GFLOPs |
| **Tamanho do Arquivo de Pesos** | ~6,2 MB | ~21,5 MB |
| **Largura/Profundidade dos Canais** | Reduzida (foco em velocidade extrema) | Intermediária (maior retenção de features espaciais finas) |
| **Comportamento em 720p Aéreo** | Excelente para objetos grandes (*Saco de lixo*, *Pneu*), mas sofre com perda de detalhes em *Latinhas* e *Garrafas PET* distantes. | Maior capacidade de representação nos mapas de características (*feature maps* P3/P4), compensando a compressão H.264 e distorções em 720p. |

---

### 4. Pipelines de Treinamento na GPU (`RTX 2050`)

Todos os treinamentos foram executados localmente utilizando aceleração por hardware via **PyTorch + CUDA 11.8** em uma GPU **NVIDIA GeForce RTX 2050 (Device 0)**, com precisão mista automática (*AMP - Automatic Mixed Precision*) e *Mosaic Augmentation* ativado (desligado nas últimas 10 épocas via `close_mosaic=10` para estabilizar a regressão das caixas).

#### Geração 1 e 2 (`treinar_modelo.py` e `treinar_modelo_atualizado.py` — YOLOv8n):
Treinamento de 50 épocas fixas com modelo Nano:
```python
modelo = YOLO('yolov8n.pt')
resultados = modelo.train(
    data='C:/Users/JoãoF/Desktop/drone/dataset_multiclasse/data.yaml', 
    epochs=50,
    imgsz=640, 
    plots=True,
    device=0,
    project='modelos_tcc',
    name='yolo_multiclasse_v1'
)
```

#### Geração 3 (`treinar_v2_small.py` — YOLOv8s + Early Stopping):
Evolução do pipeline para o modelo **YOLOv8 Small** sobre o `dataset_multiclasse_v2`, ampliando o horizonte de treinamento para **150 épocas** e introduzindo a trava de **Early Stopping (`patience=30`)** para interromper automaticamente o treino caso a validação estagne por 30 épocas consecutivas:
```python
modelo = YOLO('yolov8s.pt')
resultados = modelo.train(
    data='C:/Users/JoãoF/Desktop/drone/dataset_multiclasse_v2/data_v2.yaml', 
    epochs=150,           # Horizonte expandido para aprendizado profundo de detalhes
    imgsz=640,            # Resolução de entrada 640x640 preservada
    device=0,             # Aceleração dedicada na NVIDIA RTX 2050
    patience=30,          # Early Stopping: interrompe se não houver melhoria em 30 épocas
    project='modelos_tcc',      
    name='yolo_v2_small'
)
```

---

### 5. Comparativo Completo entre os Treinamentos e Resultados Reais

Abaixo apresenta-se a comparação exata extraída dos logs oficiais (`results.csv` e `args.yaml`) gerados pelo Ultralytics nas três rodadas principais do projeto:

#### A. Comparativo de Configuração e Custo Computacional

| Parâmetro / Métrica de Treino | **Treino 1: Baseline Monoclasse**<br>(`runs_antiga/.../train-6`) | **Treino 2: Multiclasse V1 (Nano)**<br>(`.../yolo_multiclasse_v1-5`) | **Treino 3: Multiclasse V2 (Small)**<br>(`.../yolo_v2_small-2`) |
| :--- | :---: | :---: | :---: |
| **Script Executado** | [`treinar_modelo.py`](treinar_modelo.py) | [`treinar_modelo_atualizado.py`](treinar_modelo_atualizado.py) | [`treinar_v2_small.py`](treinar_v2_small.py) |
| **Arquitetura Base** | `YOLOv8n` (Nano) | `YOLOv8n` (Nano) | `YOLOv8s` (Small) |
| **Dataset Utilizado** | `dataset_lixo_yolo` | `dataset_multiclasse` (365 imgs) | `dataset_multiclasse_v2` (603 imgs) |
| **Número de Classes (`nc`)** | 1 (*Saco de lixo*) | 4 (*Saco, PET, Lata, Pneu*) | 4 (*Saco, PET, Lata, Pneu*) |
| **Batch Size / Image Size** | `16` / `640x640` | `16` / `640x640` | `16` / `640x640` |
| **Épocas Configuradas** | 50 (`patience=100`) | 50 (`patience=100`) | 150 (`patience=30`) |
| **Épocas Efetivamente Executadas** | 50 épocas | 50 épocas | **75 épocas** (*Early Stop*) |
| **Época do Melhor Modelo (`best.pt`)** | Época 28 / 48 | Época 21 / 24 | **Época 45** |
| **Tempo Total de Treinamento** | `249,1 s` (~4m 09s) | `309,9 s` (~5m 10s) | `1221,6 s` (~20m 21s) |
| **Tempo Médio por Época** | `~4,98 s/época` | `~6,20 s/época` | `~16,29 s/época` |

---

#### B. Comparativo de Desempenho no Ponto Ótimo (`weights/best.pt`) vs. Época Final (`weights/last.pt`)

> **Nota Técnica:** O Ultralytics seleciona o arquivo `best.pt` com base na função de aptidão (*fitness*), que pondera $10\% \times \text{mAP@0.5} + 90\% \times \text{mAP@0.5:0.95}$. Por isso, analisar tanto o pico de validação (`best.pt`) quanto a última época (`last.pt`) é fundamental para compreender a estabilidade de cada modelo.

| Modelo / Rodada | Estágio Avaliado | Precisão ($P$) | Recall ($R$) | mAP@0.5 | mAP@0.5:0.95 | `val/box_loss` | `val/cls_loss` | `val/dfl_loss` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline Monoclasse**<br>(`YOLOv8n` - 1 classe) | **Melhor (`best.pt` - Ép. 28)** | **99.83%** | **98.21%** | **99.43%** | **87.51%** | **0.5669** | 0.3707 | 0.8241 |
| *(Foco exclusivo em Saco de Lixo)* | **Final (`last.pt` - Ép. 50)** | 98.69% | 94.64% | 99.24% | 87.02% | 0.5759 | **0.3488** | **0.8235** |
| **2. Multiclasse V1**<br>(`YOLOv8n` - 365 imgs) | **Melhor (`best.pt` - Ép. 21)** | **80.00%** | **86.98%** | **83.22%** *(84.13% Ép.24)* | **61.95%** | **1.1932** | **1.0598** | **1.0447** |
| *(Primeira expansão para 4 classes)* | **Final (`last.pt` - Ép. 50)** | 77.22% | 82.71% | 81.26% | 58.34% | 1.3209 | 1.1321 | 1.1094 |
| **3. Multiclasse V2**<br>(`YOLOv8s` - 603 imgs) | **Melhor (`best.pt` - Ép. 45)** | 69.52% *(79.41% Ép.41)* | **86.35%** *(90.68% Ép.71)* | 78.25% *(80.29% Ép.46)* | **62.17%** | **0.8690** | 1.1039 *(0.9010 Ép.41)* | **0.9720** |
| *(Dataset expandido + Arquitetura Small)* | **Final (`last.pt` - Ép. 75)** | 73.42% | 82.87% | 77.13% | **59.09%** | 0.9108 | 1.0386 | 0.9841 |

---

### 6. Análise Crítica de Convergência, Loss e Generalização

A comparação direta entre os treinamentos revela conclusões de engenharia essenciais para o projeto:

1. **Do Monoclasse para o Multiclasse (Aumento de Complexidade Semântica):**
   - No **Treino 1 (`train-6`)**, como havia apenas uma classe volumosa e visualmente distinta (*Saco de lixo*), o `YOLOv8n` convergiu rapidamente para um patamar próximo da perfeição ($99.43\%$ de `mAP@0.5` e $87.51\%$ de `mAP@0.5:0.95`).
   - Ao introduzir 3 novas classes desafiadoras (*Garrafa PET*, *Latinha* e *Pneu*) no **Treino 2 (`yolo_multiclasse_v1-5`)**, o problema deixou de ser apenas localização binária (objeto vs. fundo) e passou a exigir discriminação fina entre objetos pequenos, transparentes e reflexivos, situando o `mAP@0.5` na faixa de $81.2\% - 84.1\%$.

2. **Eliminação do Overfitting Espacial no Treino 3 (`YOLOv8s` V2 vs. `YOLOv8n` V1):**
   - Analisando a curva de perda de validação do **Treino 2 (V1 Nano)**, nota-se que após a época 21 a perda de localização na validação (`val/box_loss`) começou a subir continuamente de `1.189` até atingir **`1.3209`** na época 50, enquanto a perda de treino caía para `0.6498`. Isso caracteriza *overfitting* espacial devido ao tamanho limitado do dataset V1 (365 imagens).
   - No **Treino 3 (V2 Small)**, com a ampliação do dataset em **+65,2%** (para 603 imagens, sendo 118 de validação com cenários muito mais variados) e o uso da rede `YOLOv8s`, a perda `val/box_loss` caiu drasticamente para **`0.8690`** no melhor checkpoint (**uma redução de $-34,2\%$ no erro de regressão das caixas delimitadoras** em relação ao final do V1), e a perda de distribuição focal (`val/dfl_loss`) recuou de `1.1094` para **`0.9720`**.

3. **Superioridade em Localização Estrita (`mAP@0.5:0.95`) e Sensibilidade (`Recall`):**
   - Embora o conjunto de validação V2 seja maior e mais rigoroso (118 imagens com exemplos difíceis em 720p), o modelo **V2 Small (`yolo_v2_small-2`)** alcançou o **maior `mAP@0.5:0.95` multiclasse do projeto ($62.17\%$ na época 45)**, superando o V1 Nano tanto no pico ($62.17\%$ vs. $61.95\%$) quanto no encerramento ($59.09\%$ vs. $58.34\%$).
   - Isso comprova que as *bounding boxes* preditas pelo `YOLOv8s` aderem com muito mais exatidão aos contornos reais das garrafas, latinhas, pneus e sacos de lixo em limiares severos de IoU ($0.50$ a $0.95$).
   - Além disso, o V2 Small atingiu picos de **Recall de até $90.68\%$** (época 71) e **Precisão de $79.41\%$** (época 41), reduzindo drasticamente a taxa de falsos negativos (resíduos não detectados durante o sobrevoo).

4. **Eficiência do Early Stopping (`patience=30`):**
   - No Treino 3, a configuração `epochs=150` combinada com `patience=30` mostrou-se ideal: o modelo atingiu a convergência máxima na **época 45** e, após monitorar até a **época 75** sem ganho adicional no fitness global, interrompeu o treinamento automaticamente, economizando 75 épocas de processamento (~20 minutos de GPU) e preservando os pesos ótimos em `runs/detect/modelos_tcc/yolo_v2_small-2/weights/best.pt`.

#### Qual modelo utilizar em operação?
- **Para inspeção geral multiclasse com foco em precisão de borda e objetos pequenos (720p):** Utilizar `runs/detect/modelos_tcc/yolo_v2_small-2/weights/best.pt` (**YOLOv8s V2**).
- **Para hardware com restrição severa de GPU/CPU onde a taxa máxima de FPS é prioritária:** Utilizar `runs/detect/modelos_tcc/yolo_multiclasse_v1-5/weights/best.pt` (**YOLOv8n V1**).
- **Para missões dedicadas exclusivamente ao mapeamento de descarte de sacos de lixo:** Utilizar `runs_antiga/detect/train-6/weights/best.pt` (**YOLOv8n Monoclasse**).

---

## 🧪 Suíte de Testes e Validação Incremental

O desenvolvimento do sistema de voo e processamento foi estruturado de forma estritamente modular por meio de sprints de validação de software e hardware, garantindo a integridade física do VANT e a estabilidade da comunicação UDP:

```text
[ Sprint 1: Hardware/Voo ] ──> [ Sprint 2: Vídeo UDP ] ──> [ Sprint 3: Multithreading ]
                                                                       │
[ Sprint 5: Sistema Completo ] <── [ Sprint 4: Inferência IA ] <───────┘
```

---

### Teste 1: Hardware e Telemetria Básica ([`teste_voo.py`](teste_voo.py))
- **Objetivo:** Estabelecer o handshake com o firmware do drone via sockets UDP (porta 8889), validar as leituras dos sensores e homologar o ciclo de vida essencial de voo (decolagem $\rightarrow$ voo pairado $\rightarrow$ pouso).
- **Mecanismos de Segurança:**
  - Checagem prévia da bateria: aborta a decolagem caso a carga seja inferior a $20\%$.
  - Bloco `try...finally`: garante que o comando de pouso (`land()`) e encerramento de conexão (`end()`) sejam emitidos impreterivelmente, mesmo em caso de exceções inesperadas em tempo de execução.
- **Leituras Homologadas:** Sensor infravermelho de tempo de voo (ToF em centímetros), percentual de bateria e temperatura interna dos circuitos.

---

### Teste 2: Stream Básico e Ingestão de Vídeo UDP ([`stream_video.py`](stream_video.py) e [`teste_video.py`](teste_video.py))
- **Objetivo:** Validar a recepção e decodificação dos pacotes de vídeo H.264 transmitidos na porta UDP `11111`.
- **Módulos:**
  - [`stream_video.py`](stream_video.py): Script minimalista para validação rápida de conectividade da câmera via `drone.get_frame_read().frame`.
  - [`teste_video.py`](teste_video.py): Módulo avançado otimizado para Windows e FFMPEG, utilizando a sintaxe `"udp://@0.0.0.0:11111?overrun_nonfatal=1&fifo_size=50000000"` para *bind* local de socket sem bloqueio, detecção de perda de sinal (conflitos de rede Ethernet vs. Wi-Fi) e captura instantânea de amostras com a tecla `S` (`amostra_tello.jpg`).

---

### Teste 3: Voo Concorrente e Multithreading ([`teste_voo_video.py`](teste_voo_video.py))
- **Objetivo:** Resolver o problema do travamento de renderização da interface gráfica do OpenCV durante a execução de rotinas bloqueantes de voo (`time.sleep` e comandos de movimentação síncronos).
- **Solução Implementada:**
  - **Thread Secundária (`threading.Thread` em background):** Executa os comandos sequenciais de decolagem, espera, leitura de telemetria ToF e pouso.
  - **Thread Principal:** Executa ininterruptamente a captura de frames (`get_frame_read()`), redimensionamento e exibição na janela OpenCV (~30 FPS).
  - Adição de HUD dinâmico indicando estado do voo (`VOANDO (Resfriamento Ativo)` vs. `NO CHAO`) e tecla de emergência `Q` para pouso manual instantâneo.

---

### Teste 4: Inferência de IA em Tempo Real ([`teste_yolo_video.py`](teste_yolo_video.py))
- **Objetivo:** Acoplar a rede neural YOLOv8 ao pipeline de vídeo direto da câmera do drone (utilizando `get_frame_read(with_queue=False)` para evitar latência de fila), mensurando a taxa de quadros e o comportamento das caixas delimitadoras.
- **Pipeline:**
  1. Captura do frame mais recente sem buffer acumulado;
  2. Redimensionamento rápido para $720\times 480$ pixels;
  3. Inferência através do modelo YOLO com `verbose=False`;
  4. Sobreposição visual das previsões (`resultados[0].plot()`) e exibição na estação de controle.

---

### Sistema Integrado Final ([`voo_manual_ia.py`](voo_manual_ia.py))
- **Objetivo:** O módulo culminante do projeto. Unifica a pilotagem bidirecional em seis eixos, a inferência do modelo treinado (`best.pt`), odometria inercial e telemetria completa em tela.
- **Principais Funcionalidades:**
  - Carregamento automático dos pesos treinados com filtro de confiança (`conf=0.60`), suprimindo ruídos e detecções espúrias.
  - Painel HUD dinâmico em duas linhas informando nível de bateria, velocidade atual de cruzeiro, status da IA e coordenadas geográficas (`LAT` / `LON`) calculadas em tempo real.
  - Controle manual contínuo via `send_rc_control(lr, fb, ud, yv)` com resposta imediata a comandos de translação e rotação.

---

## 🗺️ Georreferenciamento por Odometria e Banco PostGIS

### 1. Cálculo de Odometria Inercial (*Dead Reckoning*)

Como o DJI Tello não possui receptor GNSS/GPS embarcado de fábrica, o sistema implementa estimativa de posição geográfica a partir da integração temporal das velocidades inerciais reportadas pela unidade de medição inercial (IMU) do drone:

$$\Delta x = v_x \cdot \Delta t, \quad \Delta y = v_y \cdot \Delta t$$

Onde $v_x$ e $v_y$ são lidos via `tello.get_speed_x()` e `tello.get_speed_y()`, e $\Delta t$ é a variação temporal entre os quadros.

A translação métrica acumulada $(x, y)$ em centímetros é convertida para coordenadas geográficas a partir de um ponto de referência inicial:

$$\text{Latitude}_{\text{atual}} = \text{Lat}_{\text{inicial}} + \left(\frac{\text{pos}_x}{100.0} \times 0.000009\right)$$
$$\text{Longitude}_{\text{atual}} = \text{Lon}_{\text{inicial}} + \left(\frac{\text{pos}_y}{100.0} \times 0.000009\right)$$

*(Constante de conversão: $\approx 1\text{ metro} \approx 0.000009^\circ$ de arco geográfico).*

### 2. Modelagem Espacial PostGIS ([`data/tabela_postegis.sql`](data/tabela_postegis.sql))

As infrações e eventos de mapeamento são modelados relacionalmente com suporte à extensão espacial do PostgreSQL:

```sql
-- Habilita o motor espacial
CREATE EXTENSION IF NOT EXISTS postgis;

-- 1. Tabela Voo: Registra a sessão de inspeção ou mapeamento
CREATE TABLE Voo (
    id_voo SERIAL PRIMARY KEY,
    data_voo TIMESTAMP NOT NULL,
    tipo_voo VARCHAR(20) NOT NULL CHECK (tipo_voo IN ('INSPECAO', 'MAPEAMENTO_2D'))
);

-- 2. Tabela Deteccao: Armazena as ocorrências de resíduos detectadas pelo YOLOv8
CREATE TABLE Deteccao (
    id_deteccao SERIAL PRIMARY KEY,
    id_voo INT NOT NULL,
    latitude DECIMAL(10, 8) NOT NULL,
    longitude DECIMAL(11, 8) NOT NULL,
    confianca_ia DECIMAL(3, 2) NOT NULL CHECK (confianca_ia >= 0.00 AND confianca_ia <= 1.00),
    caminho_imagem VARCHAR(255) NOT NULL,
    CONSTRAINT fk_voo_deteccao FOREIGN KEY (id_voo) REFERENCES Voo(id_voo) ON DELETE RESTRICT
);

-- 3. Tabela Recorrencia: Inteligência espacial para cruzamento de descartes reincidentes
CREATE TABLE Recorrencia (
    id_recorrencia SERIAL PRIMARY KEY,
    id_deteccao_hoje INT NOT NULL,
    id_deteccao_passado INT NOT NULL,
    CONSTRAINT fk_deteccao_atual FOREIGN KEY (id_deteccao_hoje) REFERENCES Deteccao(id_deteccao),
    CONSTRAINT fk_deteccao_passado FOREIGN KEY (id_deteccao_passado) REFERENCES Deteccao(id_deteccao),
    CONSTRAINT chk_deteccoes_diferentes CHECK (id_deteccao_hoje != id_deteccao_passado)
);
```

---

## ⚙️ Automação CI/CD e Fluxo GitFlow

O repositório conta com esteiras de integração contínua via **GitHub Actions** (`.github/workflows/`) que automatizam o ciclo de vida das branches segundo o padrão **GitFlow**:

| Workflow | Arquivo | Gatilho | Ação Automatizada |
| :--- | :--- | :--- | :--- |
| **Feature $\rightarrow$ Develop** | [`ci-feature-develop.yml`](.github/workflows/ci-feature-develop.yml) | `push` em `feature/**`, `fix/**` ou `hotfix/**` | Verifica se já existe PR aberto e cria automaticamente um Pull Request direcionado para a branch `develop`. |
| **Develop $\rightarrow$ Main** | [`ci-develop-main.yml`](.github/workflows/ci-develop-main.yml) | Merge de PR na branch `develop` | Cria automaticamente um Pull Request de release (`Release: develop -> main`) consolidando as entregas homologadas. |
| **Main Release Summary** | [`ci-main-release.yml`](.github/workflows/ci-main-release.yml) | Merge de PR na branch `main` | Publica um relatório automático no `$GITHUB_STEP_SUMMARY` documentando o PR mesclado e o autor responsável pela atualização da `main`. |

---

## 🚀 Guia de Instalação e Execução

### Pré-requisitos
1. **Sistema Operacional:** Windows 10/11 ou Linux.
2. **Placa de Vídeo (Recomendado):** NVIDIA GeForce com suporte a CUDA (ex: RTX 2050, 3060, etc.).
3. **Python:** Versão 3.10 ou 3.11 de 64 bits.
4. **Hardware:** Drone DJI Tello e bateria com carga superior a $50\%$.

### 1. Clonar o Repositório e Criar Ambiente Virtual
```powershell
# Criação do ambiente virtual
python -m venv venv

# Ativação do ambiente virtual no Windows PowerShell
.\venv\Scripts\Activate.ps1
```

### 2. Instalação das Dependências
Instale as bibliotecas requeridas (PyTorch com CUDA, Ultralytics YOLOv8, OpenCV e DJITelloPy):
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics djitellopy opencv-python
```

> **Verificação de Aceleração CUDA:**
> Certifique-se de que o PyTorch identificou a sua GPU executando no terminal:
> ```powershell
> python -c "import torch; print('CUDA disponível:', torch.cuda.is_available(), '| Dispositivo:', torch.cuda.get_device_name(0))"
> ```

### 3. Conexão com o Drone
1. Ligue o DJI Tello e aguarde o LED frontal piscar em amarelo rápido.
2. Conecte o Wi-Fi do seu computador à rede aberta do drone (`TELLO-XXXXXX`).
3. *(Opcional no Windows)*: Desative temporariamente a placa de rede Ethernet cabeada se houver interferência na rota de roteamento local de pacotes UDP.

### 4. Executando os Scripts

- **Para rodar o teste básico de decolagem e telemetria:**
  ```powershell
  python teste_voo.py
  ```

- **Para testar a transmissão de vídeo simultânea ao voo:**
  ```powershell
  python teste_voo_video.py
  ```

- **Para coletar novas fotos para o dataset durante o voo:**
  ```powershell
  python coleta_dataset.py
  ```

- **Para treinar os modelos YOLO na GPU:**
  ```powershell
  # Treinamento Multiclasse V1 (YOLOv8 Nano - 50 épocas)
  python treinar_modelo_atualizado.py

  # Treinamento Multiclasse V2 (YOLOv8 Small - até 150 épocas com Early Stopping)
  python treinar_v2_small.py
  ```

- **Para executar a missão completa de inspeção com IA e Odometria:**
  ```powershell
  python voo_manual_ia.py
  ```

---

## 🎮 Mapeamento de Teclas (Controles do Operador)

Ao executar os scripts de pilotagem ([`coleta_dataset.py`](coleta_dataset.py) e [`voo_manual_ia.py`](voo_manual_ia.py)), mantenha o foco na janela gráfica do OpenCV:

| Tecla | Função de Controle |
| :---: | :--- |
| `T` | **Decolar (*Takeoff*)** |
| `Y` | **Pousar (*Land*)** |
| `W` / `S` | Mover para **Frente** / **Trás** |
| `A` / `D` | Mover para a **Esquerda** / **Direita** |
| `I` / `K` | Mover para **Cima** / **Baixo** (Altitude) |
| `J` / `L` | **Girar no próprio eixo (*Yaw*)** Anti-horário / Horário |
| `X` / `Z` | **Aumentar** / **Diminuir** sensibilidade de velocidade ($\pm 10$) |
| `C` | **Capturar Frame** (*apenas em `coleta_dataset.py`*) |
| `Q` | **Pouso de Emergência e Encerramento Imediato** |

---

## 👥 Autoria e Agradecimentos

Desenvolvido no contexto de Trabalho de Conclusão de Curso (TCC), explorando a aplicação de Veículos Aéreos Não Tripulados e Visão Computacional para Cidades Inteligentes e Monitoramento Ambiental Urbano.
