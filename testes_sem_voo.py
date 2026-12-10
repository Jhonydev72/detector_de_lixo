"""Testes complementares pedidos pela banca que não exigem voo.

Executa, com o modelo em uso (detector-api/models/best.pt) e os conjuntos de
dados do repositório detector_de_lixo:

* ct06: validação a 640 e a 320 pixels com todos os parâmetros registrados
  (resolve a divergência 0,781 x 0,743 do CT06 a 320 px).
* ct07: tempo de inferência por imagem repetido 30 vezes (média e
  desvio-padrão), a 640 e a 320 pixels, como na operação (uma imagem por vez).
* dhash: verificação de imagens quase duplicadas entre o teste independente e
  o treinamento (e, para conferência, entre a validação e o treinamento).
* teste_fixo: treina as configurações da 2ª iteração (YOLOv8n, 50 épocas) e
  da 3ª (YOLOv8s, até 150 épocas, paciência 30) com o mesmo conjunto de
  treinamento e compara as duas no mesmo teste fixo (capturas de 19/10 e
  20/10/2026). Demora mais (treinamento).

Os resultados ficam na pasta ``resultados`` ao lado deste arquivo:
um JSON por teste e um RESULTADOS.md com as tabelas para o TCC.

Example:
    No PowerShell, com a .venv do detector_de_lixo ativada::

        python testes_sem_voo.py tudo
        python testes_sem_voo.py teste_fixo

    Se os repositórios não estiverem em C:\\projetos\\tcc, informe a pasta::

        python testes_sem_voo.py tudo --raiz D:\\outra\\pasta
"""

import argparse
import datetime as dt
import json
import platform
import re
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

AQUI = Path(__file__).resolve().parent
SAIDA = AQUI / "resultados"
FUSO = dt.timezone(dt.timedelta(hours=-3))
CLASSES = ["Saco de lixo", "Garrafa PET", "Latinha", "Pneu"]
DATAS_TESTE_FIXO = {"19/10", "20/10"}


# --------------------------------------------------------------------- dados
def data_da_imagem(caminho: Path) -> str:
    """Devolve a data de captura (dd/mm) a partir do timestamp no nome do arquivo."""
    m = re.search(r"(\d{10})", caminho.name)
    if not m:
        return "sem_data"
    return dt.datetime.fromtimestamp(int(m.group(1)), FUSO).strftime("%d/%m")


def imagens(pasta: Path) -> list[Path]:
    """Lista as imagens .jpg/.png de uma pasta, em ordem."""
    return sorted(p for p in pasta.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def pasta_lixo(raiz: Path) -> Path:
    """Resolve a pasta com os datasets (a própria raiz ou a subpasta detector_de_lixo)."""
    if (raiz / "dataset_multiclasse").is_dir():
        return raiz
    return raiz / "detector_de_lixo"


def caminho_modelo(raiz: Path, modelo: str | None = None) -> Path:
    """Resolve o caminho do best.pt usado no CT06 e no CT07."""
    if modelo:
        p = Path(modelo)
        if not p.is_file():
            raise FileNotFoundError(f"Modelo não encontrado: {p}")
        return p
    for candidato in (
        raiz / "detector-api" / "models" / "best.pt",
        pasta_lixo(raiz) / "runs" / "detect" / "modelos_tcc" / "yolo_multiclasse_v1-5" / "weights" / "best.pt",
    ):
        if candidato.is_file():
            return candidato
    raise FileNotFoundError(
        "Modelo best.pt não encontrado. Informe o caminho com --modelo <caminho/para/best.pt>."
    )


def conjuntos(raiz: Path) -> dict[str, list[Path]]:
    """Monta os conjuntos usados no TCC (Tabela 3) e os do teste fixo."""
    lixo = pasta_lixo(raiz)
    v1, v2 = lixo / "dataset_multiclasse", lixo / "dataset_multiclasse_v2"
    treino = imagens(v1 / "images" / "train")
    val = imagens(v1 / "images" / "val")
    v2_todas = imagens(v2 / "images" / "train") + imagens(v2 / "images" / "val")
    teste_indep = [p for p in v2_todas if data_da_imagem(p) != "08/10"]
    fixo_treino = [p for p in imagens(v2 / "images" / "train") if data_da_imagem(p) not in DATAS_TESTE_FIXO]
    fixo_val = [p for p in imagens(v2 / "images" / "val") if data_da_imagem(p) not in DATAS_TESTE_FIXO]
    fixo_teste = [p for p in v2_todas if data_da_imagem(p) in DATAS_TESTE_FIXO]
    return {
        "treino": treino, "validacao": val, "teste_independente": teste_indep,
        "fixo_treino": fixo_treino, "fixo_validacao": fixo_val, "fixo_teste": fixo_teste,
    }


def yaml_de(nome: str, treino: list[Path], val: list[Path]) -> Path:
    """Grava listas de imagens e um YAML no formato do Ultralytics."""
    pasta = SAIDA / "listas"
    pasta.mkdir(parents=True, exist_ok=True)
    lt, lv = pasta / f"{nome}_treino.txt", pasta / f"{nome}_val.txt"
    lt.write_text("\n".join(p.as_posix() for p in treino), encoding="utf-8")
    lv.write_text("\n".join(p.as_posix() for p in val), encoding="utf-8")
    y = pasta / f"{nome}.yaml"
    y.write_text(
        f"train: {lt.as_posix()}\nval: {lv.as_posix()}\nnc: 4\nnames: {CLASSES}\n", encoding="utf-8"
    )
    return y


def ambiente() -> dict:
    """Registra versões e GPU, para a reprodutibilidade."""
    import torch
    import ultralytics
    return {
        "data_execucao": dt.datetime.now(FUSO).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sem GPU (CPU)",
    }


def dispositivo():
    """Usa a GPU 0 quando houver CUDA; senão, a CPU."""
    import torch
    return 0 if torch.cuda.is_available() else "cpu"


def salvar(nome: str, dados: dict) -> None:
    """Grava o resultado de um teste em JSON."""
    SAIDA.mkdir(parents=True, exist_ok=True)
    (SAIDA / f"{nome}.json").write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")


def media_dp(valores: list[float]) -> tuple[float, float]:
    """Média aritmética e desvio-padrão amostral."""
    return statistics.mean(valores), (statistics.stdev(valores) if len(valores) > 1 else 0.0)


# ------------------------------------------------------------------ validação
def validar(modelo, yaml: Path, imgsz: int, nome: str) -> dict:
    """Roda a validação do Ultralytics com parâmetros fixos e devolve as métricas."""
    params = dict(data=str(yaml), imgsz=imgsz, batch=16, conf=0.001, iou=0.7,
                  device=dispositivo(), plots=False, verbose=False, project=str(SAIDA / "val"), name=nome, exist_ok=True)
    r = modelo.val(**params)
    ap50 = {CLASSES[int(c)]: round(float(a), 4) for c, a in zip(r.box.ap_class_index, r.box.ap50)}
    return {
        "parametros": {k: v for k, v in params.items() if k not in ("project", "name", "exist_ok")},
        "mAP50": round(float(r.box.map50), 4),
        "mAP50_95": round(float(r.box.map), 4),
        "precisao": round(float(r.box.mp), 4),
        "revocacao": round(float(r.box.mr), 4),
        "AP50_por_classe": ap50,
        "tempo_ms_por_imagem": {k: round(float(v), 2) for k, v in r.speed.items()},
    }


def ct06(raiz: Path, modelo_path: str | None = None) -> dict:
    """CT06 a 640 e a 320 pixels, no conjunto de validação, com o modelo em uso."""
    from ultralytics import YOLO
    c = conjuntos(raiz)
    y = yaml_de("validacao_tcc", c["treino"], c["validacao"])
    mp = caminho_modelo(raiz, modelo_path)
    modelo = YOLO(str(mp))
    res = {"ambiente": ambiente(), "modelo": f"{mp.as_posix()} (2ª iteração)"}
    for sz in (640, 320):
        res[f"imgsz_{sz}"] = validar(modelo, y, sz, f"ct06_{sz}")
    salvar("ct06", res)
    return res


# ------------------------------------------------------------ tempo (CT07)
def ct07(raiz: Path, repeticoes: int = 30, modelo_path: str | None = None) -> dict:
    """Mede o tempo de inferência por imagem, uma imagem por vez, repetido N vezes."""
    from ultralytics import YOLO
    c = conjuntos(raiz)
    modelo = YOLO(str(caminho_modelo(raiz, modelo_path)))
    fotos = [np.ascontiguousarray(np.array(Image.open(p).convert("RGB"))[:, :, ::-1]) for p in c["validacao"]]
    disp = dispositivo()
    res = {"ambiente": ambiente(), "repeticoes": repeticoes, "imagens_por_repeticao": len(fotos),
           "parametros": {"conf": 0.60, "device": str(disp), "modo": "predict, 1 imagem por chamada"}}
    for sz in (640, 320):
        for f in fotos[:10]:  # aquecimento da GPU, fora da medição
            modelo.predict(f, imgsz=sz, conf=0.60, device=disp, verbose=False)
        por_rodada = []
        for _ in range(repeticoes):
            tempos = []
            for f in fotos:
                r = modelo.predict(f, imgsz=sz, conf=0.60, device=disp, verbose=False)
                tempos.append(r[0].speed["inference"])
            por_rodada.append(statistics.mean(tempos))
        m, s = media_dp(por_rodada)
        res[f"imgsz_{sz}"] = {"media_ms": round(m, 2), "dp_ms": round(s, 2),
                              "minimo_ms": round(min(por_rodada), 2), "maximo_ms": round(max(por_rodada), 2),
                              "media_por_rodada_ms": [round(x, 2) for x in por_rodada]}
    salvar("ct07", res)
    return res


# -------------------------------------------------------------------- dHash
def dhash(caminho: Path) -> int:
    """Hash de diferença de 256 bits (imagem reduzida a 17 x 16 em tons de cinza)."""
    img = Image.open(caminho).convert("L").resize((17, 16), Image.LANCZOS)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def distancias_minimas(alvo: list[Path], referencia: list[Path]) -> list[int]:
    """Para cada imagem de `alvo`, a menor distância de Hamming até `referencia`."""
    ref = [dhash(p) for p in referencia]
    return [min(bin(h ^ r).count("1") for r in ref) for h in (dhash(p) for p in alvo)]


def verificar_duplicatas(raiz: Path) -> dict:
    """Verifica quase duplicatas entre teste x treino e validação x treino (limite: 30 bits)."""
    c = conjuntos(raiz)
    res = {"limite_bits": 30, "total_bits": 256}
    for nome in ("teste_independente", "validacao"):
        d = distancias_minimas(c[nome], c["treino"])
        res[f"{nome}_x_treino"] = {
            "imagens": len(d), "minimo": min(d), "mediana": statistics.median(d),
            "ate_30_bits": sum(1 for x in d if x <= 30),
        }
    salvar("dhash", res)
    return res


# --------------------------------------------------------------- teste fixo
def teste_fixo(raiz: Path) -> dict:
    """Treina a 2ª e a 3ª configuração com os mesmos dados e compara no mesmo teste fixo."""
    from ultralytics import YOLO
    c = conjuntos(raiz)
    lixo = pasta_lixo(raiz)
    y_treino = yaml_de("fixo", c["fixo_treino"], c["fixo_validacao"])
    y_aval = {
        "treino": yaml_de("fixo_aval_treino", c["fixo_treino"], c["fixo_treino"]),
        "validacao": y_treino,
        "teste_fixo": yaml_de("fixo_aval_teste", c["fixo_treino"], c["fixo_teste"]),
    }
    configs = {
        "2a_iteracao_yolov8n": dict(base="yolov8n.pt", epochs=50, patience=100),
        "3a_iteracao_yolov8s": dict(base="yolov8s.pt", epochs=150, patience=30),
    }
    res = {"ambiente": ambiente(),
           "divisao": {k: len(c[k]) for k in ("fixo_treino", "fixo_validacao", "fixo_teste")},
           "datas_teste": sorted(DATAS_TESTE_FIXO)}
    for nome, cfg in configs.items():
        inicio = time.time()
        modelo = YOLO(str(lixo / cfg["base"]))
        modelo.train(data=str(y_treino), epochs=cfg["epochs"], patience=cfg["patience"], imgsz=640,
                     batch=16, seed=0, deterministic=True, device=dispositivo(), plots=True,
                     project=str(SAIDA / "treinos"), name=nome, exist_ok=True)
        melhor = YOLO(str(SAIDA / "treinos" / nome / "weights" / "best.pt"))
        aval = {k: validar(melhor, y, 640, f"{nome}_{k}") for k, y in y_aval.items()}
        res[nome] = {"config": cfg, "minutos_treino": round((time.time() - inicio) / 60, 1), **aval,
                     "diferenca_treino_teste_mAP50": round(aval["treino"]["mAP50"] - aval["teste_fixo"]["mAP50"], 4)}
    salvar("teste_fixo", res)
    return res


# ------------------------------------------------------------------ relatório
def relatorio() -> None:
    """Junta os JSON existentes em um RESULTADOS.md com tabelas prontas para o TCC."""
    L = ["# Resultados dos testes sem voo", ""]
    def carregar(n):
        p = SAIDA / f"{n}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    a = carregar("ct06")
    if a:
        L += ["## CT06 (validação, modelo em uso)", "", f"Ambiente: {a['ambiente']}", "",
              "| Resolução | mAP@0,5 | mAP@0,5:0,95 | Precisão | Revocação | " + " | ".join(f"AP {c}" for c in CLASSES) + " |",
              "|---|---|---|---|---|" + "---|" * len(CLASSES)]
        for sz in (640, 320):
            r = a[f"imgsz_{sz}"]
            L.append(f"| {sz} px | {r['mAP50']} | {r['mAP50_95']} | {r['precisao']} | {r['revocacao']} | "
                     + " | ".join(str(r["AP50_por_classe"].get(c, "-")) for c in CLASSES) + " |")
        L += ["", f"Parâmetros: {a['imgsz_640']['parametros']}", ""]
    b = carregar("ct07")
    if b:
        L += ["## CT07 (tempo de inferência, uma imagem por vez)", "",
              f"{b['repeticoes']} repetições de {b['imagens_por_repeticao']} imagens. Ambiente: {b['ambiente']}", "",
              "| Resolução | Média (ms) | Desvio-padrão (ms) | Mínimo | Máximo |", "|---|---|---|---|---|"]
        for sz in (640, 320):
            r = b[f"imgsz_{sz}"]
            L.append(f"| {sz} px | {r['media_ms']} | {r['dp_ms']} | {r['minimo_ms']} | {r['maximo_ms']} |")
        L.append("")
    h = carregar("dhash")
    if h:
        L += ["## Verificação de quase duplicatas (dHash de 256 bits)", "",
              "| Comparação | Imagens | Mínimo (bits) | Mediana (bits) | Até 30 bits |", "|---|---|---|---|---|"]
        for k in ("teste_independente_x_treino", "validacao_x_treino"):
            r = h[k]
            L.append(f"| {k.replace('_', ' ')} | {r['imagens']} | {r['minimo']} | {r['mediana']} | {r['ate_30_bits']} |")
        L.append("")
    t = carregar("teste_fixo")
    if t:
        L += ["## Comparação das configurações no mesmo teste fixo", "",
              f"Divisão: {t['divisao']}; datas do teste: {t['datas_teste']}", "",
              "| Configuração | mAP@0,5 treino | mAP@0,5 validação | mAP@0,5 teste fixo | Diferença treino-teste | mAP@0,5:0,95 teste | Minutos |",
              "|---|---|---|---|---|---|---|"]
        for k in ("2a_iteracao_yolov8n", "3a_iteracao_yolov8s"):
            r = t[k]
            L.append(f"| {k} | {r['treino']['mAP50']} | {r['validacao']['mAP50']} | {r['teste_fixo']['mAP50']} | "
                     f"{r['diferenca_treino_teste_mAP50']} | {r['teste_fixo']['mAP50_95']} | {r['minutos_treino']} |")
        L.append("")
    (SAIDA / "RESULTADOS.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Relatório gravado em {SAIDA / 'RESULTADOS.md'}")


def main() -> None:
    """Interpreta a linha de comando e executa os testes pedidos."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("teste", choices=["ct06", "ct07", "dhash", "teste_fixo", "tudo"],
                    help="'tudo' roda ct06, ct07 e dhash (sem treinamento)")
    ap.add_argument("--raiz", default=str(AQUI), help="pasta do projeto (ou pasta que contém detector-api e detector_de_lixo)")
    ap.add_argument("--modelo", default=None, help="caminho opcional para o best.pt usado no CT06 e CT07")
    ap.add_argument("--repeticoes", type=int, default=30, help="repetições do CT07 (padrão: 30)")
    a = ap.parse_args()
    raiz = Path(a.raiz)
    if a.teste in ("ct06", "tudo"):
        print(json.dumps(ct06(raiz, a.modelo), ensure_ascii=False, indent=2))
    if a.teste in ("ct07", "tudo"):
        r = ct07(raiz, a.repeticoes, a.modelo)
        print({k: v for k, v in r.items() if k.startswith("imgsz")})
    if a.teste in ("dhash", "tudo"):
        print(json.dumps(verificar_duplicatas(raiz), ensure_ascii=False, indent=2))
    if a.teste == "teste_fixo":
        print(json.dumps(teste_fixo(raiz), ensure_ascii=False, indent=2))
    relatorio()


if __name__ == "__main__":
    main()
