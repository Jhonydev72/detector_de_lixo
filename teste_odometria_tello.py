"""Controle manual pelo teclado + câmera ao vivo (OpenCV) + medição de odometria do Tello (seção 3.6.2).

Permite pilotar o DJI Tello livremente pelo teclado enquanto acompanha o vídeo
da câmera em tempo real via OpenCV (UDP 11111) e integra vgx/vgy lidos na porta
8890, exatamente como faz a API (Equações 10 e 11). Ao encerrar, exibe o
deslocamento estimado nas duas hipóteses de unidade (cm/s e dm/s) e registra a
comparação com a trena em odometria_tello.csv.

Procedimento (com a API do projeto DESLIGADA):
  1. Marque no chão o ponto de decolagem com fita; posicione o drone sobre a marca.
  2. python teste_odometria_tello.py --rodada 1
     (ou apenas: python teste_odometria_tello.py)
  3. Controle o drone pelo teclado com a janela de vídeo em foco:
       [T] Decolar  |  [Y] Pousar  |  [Espaço] Parar (pairar)
       [W/S] ou [↑/↓] Frente / Trás
       [A/D] ou [←/→] Esquerda / Direita
       [I/K] Subir / Descer
       [J/L] Girar esquerda / direita (Yaw)
       [X/Z] ou [+/-] Aumentar / Diminuir velocidade (10 a 100)
       [R] Zerar odometria   |  [M] Pausar / retomar odometria
       [H] Mostrar / ocultar legenda de teclas na tela
       [E] Emergência (corta motores)  |  [Q / Esc] Pousar e finalizar
  4. Meça com a trena a distância real entre a marca e o ponto de pouso e digite quando pedir.
  5. Repita pelo menos 5 vezes. As linhas vão para odometria_tello.csv.
"""
import argparse
import csv
import ctypes
import math
import os
import socket
import sys
import threading
import time

import cv2
import numpy as np

TELLO = ('192.168.10.1', 8889)
URL_VIDEO = 'udp://@0.0.0.0:11111?overrun_nonfatal=1&fifo_size=50000000&timeout=3000000'
CSV_ARQUIVO = 'odometria_tello.csv'
LARGURA_JANELA = 960
ALTURA_JANELA = 720

# Códigos de tecla virtual (Windows) para leitura simultânea e sem atraso de repetição
VK_WINDOWS = {
    'w': 0x57, 's': 0x53, 'a': 0x41, 'd': 0x44,
    'i': 0x49, 'k': 0x4B, 'j': 0x4A, 'l': 0x4C,
    'up': 0x26, 'down': 0x28, 'left': 0x25, 'right': 0x27,
    'space': 0x20,
    't': 0x54, 'y': 0x59, 'x': 0x58, 'z': 0x5A,
    'plus': 0xBB, 'kp_add': 0x6B,
    'minus': 0xBD, 'kp_sub': 0x6D,
    'r': 0x52, 'm': 0x4D, 'e': 0x45, 'h': 0x48,
    'q': 0x51, 'esc': 0x1B,
}


def proxima_rodada(caminho=CSV_ARQUIVO):
    """Retorna o próximo número de rodada com base no CSV existente."""
    if not os.path.exists(caminho):
        return 1
    try:
        with open(caminho, 'r', newline='') as f:
            linhas = list(csv.reader(f, delimiter=';'))
        if len(linhas) <= 1:
            return 1
        return int(linhas[-1][0]) + 1
    except Exception:
        return 1


def tecla_pressionada_win(nome):
    """Verifica o estado físico atual da tecla no Windows (sem atraso de repetição)."""
    vk = VK_WINDOWS.get(nome)
    if vk is None:
        return False
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


class ControladorOdometriaTello:
    def __init__(self, rodada, velocidade_inicial=50, cm_ref=None, usar_video=True):
        self.rodada = rodada
        self.velocidade = max(10, min(100, velocidade_inicial))
        self.cm_ref = cm_ref
        self.usar_video = usar_video

        # Sockets UDP (comandos na 8889, telemetria/estado na 8890)
        self.cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cmd.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.cmd.bind(('', 8889))
        self.cmd.settimeout(10)

        self.st = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.st.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.st.bind(('', 8890))
        self.st.settimeout(1)

        self.cmd_lock = threading.Lock()
        self.dados_lock = threading.Lock()
        self.frame_lock = threading.Lock()

        self.ocupado = threading.Event()  # Bloqueia envio de RC durante takeoff/land
        self.ativo = threading.Event()    # Controla se a odometria está integrando
        self.fim = threading.Event()

        self.no_ar = False
        self.stream_ativo = False
        self.encerrando = False
        self.mostrar_ajuda = True
        self.status_texto = 'Conectando...'
        self.ultimo_cmd = '-'
        self.rc_atual = (0, 0, 0, 0)

        # Frame mais recente da câmera do drone
        self.ultimo_frame = None
        self.tempo_ultimo_frame = 0.0

        # Estado de odometria e telemetria
        self.soma = {'x': 0.0, 'y': 0.0}
        self.amostras = 0
        self.telemetria = {
            'bat': '--',
            'h': '0',
            'tof': '0',
            'vgx': '0',
            'vgy': '0',
            'vgz': '0',
            'yaw': '0',
        }

        self.usando_win_api = sys.platform == 'win32'
        self.teclas_ativas = set()
        self.janela_focada = True

    def send_cmd(self, c, timeout=10.0):
        """Envia comando textual do SDK que retorna resposta (ex.: takeoff, land)."""
        with self.cmd_lock:
            self.cmd.settimeout(timeout)
            self.cmd.sendto(c.encode(), TELLO)
            try:
                r = self.cmd.recv(1024).decode(errors='ignore').strip()
            except socket.timeout:
                r = 'sem resposta'
            except OSError:
                r = 'socket fechado'
        print(f'{c} -> {r}')
        self.ultimo_cmd = f'{c} -> {r}'
        return r

    def send_rc(self, lr, fb, ud, yv):
        """Envia comando RC contínuo (não gera resposta na porta 8889)."""
        if self.ocupado.is_set() or self.fim.is_set():
            return
        pacote = f'rc {int(lr)} {int(fb)} {int(ud)} {int(yv)}'.encode()
        try:
            self.cmd.sendto(pacote, TELLO)
        except OSError:
            pass
        self.rc_atual = (int(lr), int(fb), int(ud), int(yv))

    def ler_estado(self):
        """Lê pacotes de estado da porta 8890 e integra vgx/vgy quando ativo."""
        t_ant = None
        while not self.fim.is_set():
            try:
                s = self.st.recv(1024).decode(errors='ignore')
            except socket.timeout:
                continue
            except OSError:
                break
            d = dict(kv.split(':') for kv in s.strip().strip(';').split(';') if ':' in kv)
            t = time.time()
            with self.dados_lock:
                for chave in self.telemetria:
                    if chave in d:
                        self.telemetria[chave] = d[chave]
                if self.ativo.is_set() and t_ant is not None:
                    dt = t - t_ant
                    self.soma['x'] += float(d.get('vgx', 0)) * dt
                    self.soma['y'] += float(d.get('vgy', 0)) * dt
                    self.amostras += 1
            t_ant = t

    def ler_video(self):
        """Captura frames da câmera do Tello em thread dedicada (UDP 11111 via OpenCV/FFMPEG)."""
        while not self.fim.is_set():
            cap = cv2.VideoCapture(URL_VIDEO, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                time.sleep(0.5)
                continue

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            falhas = 0
            try:
                while not self.fim.is_set():
                    ret, frame = cap.read()
                    if not ret or frame is None or frame.size == 0:
                        falhas += 1
                        if falhas > 30:
                            break
                        time.sleep(0.01)
                        continue
                    falhas = 0
                    with self.frame_lock:
                        self.ultimo_frame = frame
                        self.tempo_ultimo_frame = time.time()
            finally:
                cap.release()

    def conectar(self):
        """Inicializa modo SDK, consulta bateria e ativa o stream de vídeo da câmera."""
        threading.Thread(target=self.ler_estado, daemon=True).start()
        resp = self.send_cmd('command', timeout=3.0)
        if resp == 'ok':
            bat = self.send_cmd('battery?', timeout=2.0)
            if bat.isdigit():
                with self.dados_lock:
                    self.telemetria['bat'] = bat
            if self.usar_video:
                # Reinicia stream para limpar buffer anterior do drone
                self.send_cmd('streamoff', timeout=2.0)
                time.sleep(0.3)
                if self.send_cmd('streamon', timeout=3.0) == 'ok':
                    self.stream_ativo = True
                threading.Thread(target=self.ler_video, daemon=True).start()
            self.status_texto = 'PRONTO NO CHAO (pressione T para decolar)'
        else:
            if self.usar_video:
                threading.Thread(target=self.ler_video, daemon=True).start()
            self.status_texto = 'SEM RESPOSTA DO TELLO (verifique o Wi-Fi)'

    def zerar_odometria(self):
        with self.dados_lock:
            self.soma['x'] = 0.0
            self.soma['y'] = 0.0
            self.amostras = 0
        print('Odometria zerada.')
        self.ultimo_cmd = 'odometria zerada'

    def alternar_odometria(self):
        if self.ativo.is_set():
            self.ativo.clear()
            print('Medição de odometria PAUSADA.')
            self.ultimo_cmd = 'odometria pausada'
        else:
            self.ativo.set()
            print('Medição de odometria ATIVADA.')
            self.ultimo_cmd = 'odometria ativada'

    def decolar_async(self):
        if self.ocupado.is_set() or self.encerrando:
            return

        def _tarefa():
            self.ocupado.set()
            self.status_texto = 'DECOLANDO...'
            resp = self.send_cmd('takeoff', timeout=15.0)
            if resp != 'error':
                self.no_ar = True
                self.ativo.set()
                self.status_texto = 'VOANDO - CONTROLE MANUAL ATIVO'
            else:
                self.status_texto = 'ERRO AO DECOLAR (verifique bateria/superficie)'
            self.ocupado.clear()

        threading.Thread(target=_tarefa, daemon=True).start()

    def pousar_async(self):
        if self.ocupado.is_set() or self.encerrando:
            return

        def _tarefa():
            self.ocupado.set()
            self.status_texto = 'POUSANDO...'
            try:
                self.cmd.sendto(b'rc 0 0 0 0', TELLO)
            except OSError:
                pass
            self.rc_atual = (0, 0, 0, 0)
            time.sleep(0.3)
            self.ativo.clear()
            self.send_cmd('land', timeout=15.0)
            self.no_ar = False
            self.status_texto = 'POUSADO (T para decolar | Q para finalizar)'
            self.ocupado.clear()

        threading.Thread(target=_tarefa, daemon=True).start()

    def emergencia_async(self):
        """Envia parada imediata dos motores sem aguardar lock de outros comandos."""
        self.ativo.clear()
        self.no_ar = False
        self.status_texto = 'EMERGENCIA - MOTORES CORTADOS'
        self.ultimo_cmd = 'emergency -> enviado'
        try:
            self.cmd.sendto(b'emergency', TELLO)
        except OSError:
            pass
        print('emergency -> enviado imediatamente')

    def tecla_ativa(self, nome):
        if not self.janela_focada:
            return False
        if self.usando_win_api:
            return tecla_pressionada_win(nome)
        return nome in self.teclas_ativas

    def calcular_rc(self):
        """Calcula o vetor (lr, fb, ud, yv) com base nas teclas atualmente pressionadas."""
        if self.tecla_ativa('space'):
            return 0, 0, 0, 0

        v = self.velocidade
        lr = fb = ud = yv = 0

        if self.tecla_ativa('w') or self.tecla_ativa('up'):
            fb += v
        if self.tecla_ativa('s') or self.tecla_ativa('down'):
            fb -= v
        if self.tecla_ativa('d') or self.tecla_ativa('right'):
            lr += v
        if self.tecla_ativa('a') or self.tecla_ativa('left'):
            lr -= v
        if self.tecla_ativa('i'):
            ud += v
        if self.tecla_ativa('k'):
            ud -= v
        if self.tecla_ativa('l'):
            yv += v
        if self.tecla_ativa('j'):
            yv -= v

        return lr, fb, ud, yv

    def encerrar_voo(self):
        """Pousa com segurança (se estiver no ar), encerra stream e fecha os sockets."""
        self.encerrando = True
        self.ativo.clear()
        try:
            self.cmd.sendto(b'rc 0 0 0 0', TELLO)
        except OSError:
            pass
        espera_ate = time.time() + 16.0
        while self.ocupado.is_set() and time.time() < espera_ate:
            time.sleep(0.1)
        if self.no_ar:
            print('Pousando antes de encerrar...')
            self.send_cmd('land', timeout=15.0)
            self.no_ar = False
        if self.stream_ativo:
            self.send_cmd('streamoff', timeout=2.0)
            self.stream_ativo = False
        self.fim.set()
        for sock in (self.cmd, self.st):
            try:
                sock.close()
            except OSError:
                pass

    def _desenhar_hud(self, frame, focado):
        """Desenha telemetria, odometria, status de foco e legenda sobre o frame do OpenCV."""
        img = frame.copy()
        h, w = img.shape[:2]

        with self.dados_lock:
            tel = dict(self.telemetria)
            sx, sy = self.soma['x'], self.soma['y']
            am = self.amostras

        est = math.hypot(sx, sy)
        gravando = self.ativo.is_set()

        # Barra superior semi-transparente
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 118), (18, 22, 30), -1)
        if self.mostrar_ajuda:
            cv2.rectangle(overlay, (0, h - 78), (w, h), (18, 22, 30), -1)
        cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

        # Cor do status
        if self.no_ar:
            cor_status = (80, 220, 100)
        elif any(p in self.status_texto for p in ('ERRO', 'EMERGENCIA', 'SEM RESPOSTA')):
            cor_status = (80, 80, 255)
        else:
            cor_status = (255, 190, 90)

        fonte = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, self.status_texto, (14, 26), fonte, 0.65, cor_status, 2, cv2.LINE_AA)
        cv2.putText(img, f'Rodada {self.rodada}', (w - 135, 26), fonte, 0.65, (230, 235, 245), 2, cv2.LINE_AA)

        linha_tel = (
            f"Bateria: {tel['bat']}%  |  Altura: {tel['h']} cm  |  ToF: {tel['tof']} cm  |  "
            f"Yaw: {tel['yaw']} deg  |  Vel: {self.velocidade}/100"
        )
        cv2.putText(img, linha_tel, (14, 54), fonte, 0.55, (235, 240, 245), 1, cv2.LINE_AA)

        cor_odo = (80, 235, 110) if gravando else (70, 200, 255)
        linha_odo = (
            f"Odometria [{'GRAVANDO' if gravando else 'PAUSADA'}] (n={am})  |  "
            f"Est: {est:.0f} cm (cm/s) | {est * 10:.0f} cm (dm/s)  |  dx={sx:.1f} dy={sy:.1f}"
        )
        cv2.putText(img, linha_odo, (14, 80), fonte, 0.55, cor_odo, 1, cv2.LINE_AA)

        lr, fb, ud, yv = self.rc_atual
        linha_rc = (
            f"RC [LR={lr:+4d} FB={fb:+4d} UD={ud:+4d} YAW={yv:+4d}]  |  "
            f"vgx={tel['vgx']} vgy={tel['vgy']} vgz={tel['vgz']}  |  Cmd: {self.ultimo_cmd}"
        )
        cv2.putText(img, linha_rc, (14, 105), fonte, 0.48, (185, 195, 210), 1, cv2.LINE_AA)

        # Aviso central caso a janela perca foco
        if not focado:
            cv2.rectangle(img, (120, h // 2 - 28), (w - 120, h // 2 + 24), (30, 30, 190), -1)
            cv2.putText(
                img, 'JANELA SEM FOCO - CLIQUE AQUI PARA PILOTAR (DRONE PARADO)',
                (140, h // 2 + 6), fonte, 0.62, (255, 255, 255), 2, cv2.LINE_AA
            )

        # Legenda de controles na parte inferior
        if self.mostrar_ajuda:
            l1 = '[T] Decolar  |  [Y] Pousar  |  [Espaco] Freio  |  [E] EMERGENCIA  |  [Q/Esc] Pousar e Sair'
            l2 = '[W/S ou Setas] Frente/Tras  |  [A/D ou Setas] Esq/Dir  |  [I/K] Subir/Descer  |  [J/L] Yaw'
            l3 = '[X/Z ou +/-] Velocidade  |  [R] Zerar Odometria  |  [M] Pausar/Retomar Odom.  |  [H] Ocultar Ajuda'
            cv2.putText(img, l1, (14, h - 54), fonte, 0.48, (230, 235, 245), 1, cv2.LINE_AA)
            cv2.putText(img, l2, (14, h - 32), fonte, 0.48, (230, 235, 245), 1, cv2.LINE_AA)
            cv2.putText(img, l3, (14, h - 10), fonte, 0.48, (180, 195, 215), 1, cv2.LINE_AA)

        return img

    def _obter_canvas_video(self):
        """Retorna o frame mais recente redimensionado ou uma tela de espera."""
        with self.frame_lock:
            frame = self.ultimo_frame
            idade = time.time() - self.tempo_ultimo_frame if frame is not None else 999.0

        if frame is not None and idade < 2.5:
            if frame.shape[1] != LARGURA_JANELA or frame.shape[0] != ALTURA_JANELA:
                return cv2.resize(frame, (LARGURA_JANELA, ALTURA_JANELA))
            return frame

        tela = np.full((ALTURA_JANELA, LARGURA_JANELA, 3), (24, 28, 36), dtype=np.uint8)
        msg = (
            'Aguardando sinal de video do DJI Tello (UDP 11111)...'
            if self.usar_video else
            'Video desativado (--sem-video)'
        )
        cv2.putText(
            tela, msg, (180, ALTURA_JANELA // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (170, 185, 205), 2, cv2.LINE_AA
        )
        return tela

    def executar_interface(self):
        """Abre a janela OpenCV com vídeo ao vivo, HUD e controle contínuo pelo teclado."""
        titulo = f'Controle Tello - Odometria (Rodada {self.rodada})'
        cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(titulo, LARGURA_JANELA, ALTURA_JANELA)

        user32 = ctypes.windll.user32 if self.usando_win_api else None
        hwnd = 0
        acoes_win = ('t', 'y', 'x', 'z', 'plus', 'kp_add', 'minus', 'kp_sub', 'r', 'm', 'e', 'h', 'q', 'esc')
        acoes_anteriores = set()

        def processar_acao(acao):
            if acao == 't':
                self.decolar_async()
            elif acao == 'y':
                self.pousar_async()
            elif acao in ('x', 'plus', 'kp_add'):
                self.velocidade = min(100, self.velocidade + 10)
            elif acao in ('z', 'minus', 'kp_sub'):
                self.velocidade = max(10, self.velocidade - 10)
            elif acao == 'r':
                self.zerar_odometria()
            elif acao == 'm':
                self.alternar_odometria()
            elif acao == 'h':
                self.mostrar_ajuda = not self.mostrar_ajuda
            elif acao == 'e':
                self.emergencia_async()
            elif acao in ('q', 'esc'):
                self.encerrando = True

        try:
            while not self.encerrando:
                base = self._obter_canvas_video()
                hud = self._desenhar_hud(base, self.janela_focada)
                cv2.imshow(titulo, hud)

                tecla_cv = cv2.waitKey(30) & 0xFF

                # Verifica se o usuário fechou a janela pelo botão [X]
                if cv2.getWindowProperty(titulo, cv2.WND_PROP_VISIBLE) < 1:
                    break

                if self.usando_win_api:
                    if hwnd == 0:
                        hwnd = user32.FindWindowW(None, titulo)
                    fg = user32.GetForegroundWindow()
                    focado = (hwnd == 0) or (fg == hwnd) or (user32.GetParent(fg) == hwnd)
                    self.janela_focada = focado

                    if focado:
                        acoes_atuais = {a for a in acoes_win if tecla_pressionada_win(a)}
                        for nova in acoes_atuais - acoes_anteriores:
                            processar_acao(nova)
                        acoes_anteriores = acoes_atuais
                    else:
                        acoes_anteriores.clear()
                else:
                    # Fallback para sistemas não-Windows via cv2.waitKey
                    self.janela_focada = True
                    self.teclas_ativas.clear()
                    mapa_cv = {
                        ord('w'): 'w', ord('s'): 's', ord('a'): 'a', ord('d'): 'd',
                        ord('i'): 'i', ord('k'): 'k', ord('j'): 'j', ord('l'): 'l',
                        ord(' '): 'space',
                    }
                    if tecla_cv in mapa_cv:
                        self.teclas_ativas.add(mapa_cv[tecla_cv])
                    elif tecla_cv in (ord('q'), 27):
                        processar_acao('q')
                    elif tecla_cv == ord('t'):
                        processar_acao('t')
                    elif tecla_cv == ord('y'):
                        processar_acao('y')
                    elif tecla_cv in (ord('x'), ord('+'), ord('=')):
                        processar_acao('x')
                    elif tecla_cv in (ord('z'), ord('-')):
                        processar_acao('z')
                    elif tecla_cv == ord('r'):
                        processar_acao('r')
                    elif tecla_cv == ord('m'):
                        processar_acao('m')
                    elif tecla_cv == ord('h'):
                        processar_acao('h')
                    elif tecla_cv == ord('e'):
                        processar_acao('e')

                lr, fb, ud, yv = self.calcular_rc() if self.janela_focada else (0, 0, 0, 0)
                if self.no_ar or any((lr, fb, ud, yv)):
                    self.send_rc(lr, fb, ud, yv)
                else:
                    self.rc_atual = (0, 0, 0, 0)
        finally:
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description='Controle manual do DJI Tello com visão da câmera (OpenCV) e odometria.')
    ap.add_argument('--rodada', type=int, default=None, help='número da rodada para o CSV (padrão: próxima automática)')
    ap.add_argument('--velocidade', type=int, default=50, help='velocidade inicial do controle manual (10 a 100)')
    ap.add_argument('--cm', type=int, default=None, help='distância de referência opcional (em cm) para registro no CSV')
    ap.add_argument('--sem-video', action='store_true', help='desativa o stream de vídeo da câmera do drone')
    a = ap.parse_args()

    rodada = a.rodada if a.rodada is not None else proxima_rodada()
    ctrl = ControladorOdometriaTello(
        rodada=rodada,
        velocidade_inicial=a.velocidade,
        cm_ref=a.cm,
        usar_video=not a.sem_video,
    )

    try:
        ctrl.conectar()
        ctrl.executar_interface()
    except KeyboardInterrupt:
        print('\nInterrompido pelo usuário.')
    finally:
        ctrl.encerrar_voo()

    with ctrl.dados_lock:
        sx, sy = ctrl.soma['x'], ctrl.soma['y']
        amostras = ctrl.amostras

    est = math.hypot(sx, sy)  # soma de v·Δt na unidade informada pelo drone
    cm_se_cms = est           # se vgx estiver em cm/s
    cm_se_dms = est * 10      # se vgx estiver em dm/s

    print(f'\nAmostras de estado: {amostras}')
    print(f'Deslocamento estimado: {cm_se_cms:.0f} cm (se cm/s)  |  {cm_se_dms:.0f} cm (se dm/s)')

    while True:
        entrada = input('Distância real medida com a trena (cm) [Enter para não gravar]: ').strip()
        if not entrada:
            print('Registro ignorado (nenhuma distância informada).')
            return
        try:
            real = float(entrada.replace(',', '.'))
            break
        except ValueError:
            print('Valor inválido. Digite apenas o número em cm (ex.: 300 ou 295,5).')

    comando_col = a.cm if a.cm is not None else 'manual'
    novo = not os.path.exists(CSV_ARQUIVO)
    with open(CSV_ARQUIVO, 'a', newline='') as f:
        w = csv.writer(f, delimiter=';')
        if novo:
            w.writerow(['rodada', 'comando_cm', 'real_cm', 'estimado_se_cm_s', 'estimado_se_dm_s', 'erro_se_cm_s', 'erro_se_dm_s'])
        w.writerow([rodada, comando_col, real, round(cm_se_cms), round(cm_se_dms), round(cm_se_cms - real), round(cm_se_dms - real)])
    print(f'Gravado em {CSV_ARQUIVO}')


if __name__ == '__main__':
    main()
