"""Teste de recepção do vídeo do Tello na estação base, lido pelo OpenCV na porta UDP 11111.

Example:
    ::

        python teste_video.py

    Pressione Q para encerrar ou S para salvar o quadro atual.
"""

import cv2
import time
import logging
from djitellopy import Tello

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s"
)

class AnalisadorVideoTeste:
    """Validação da recepção de quadros na estação base.

    Lê o vídeo diretamente da porta UDP 11111 com o OpenCV (FFmpeg), em vez do
    leitor do djitellopy, com parâmetros que evitam o bloqueio do socket no
    Windows.

    Attributes:
        tello (djitellopy.Tello): instância do drone.
    """
    def __init__(self):
        """Cria a instância do drone, ainda sem conectar."""
        self.tello = Tello()

    def testar_stream_ao_vivo(self):
        """Conecta, liga a câmera e exibe o vídeo até o operador pressionar Q.

        A tecla S salva o quadro atual em ``amostra_tello.jpg``. Depois de 50 leituras
        vazias seguidas, o teste é encerrado por falta de sinal.

        Returns:
            None: erros são registrados no log; ao sair, a captura e a janela são
            fechadas e a câmera é desligada.
        """
        cap = None
        try:
            logging.info("Conectando ao DJI Tello...")
            self.tello.connect()
            logging.info(f"Conexão OK! Bateria atual: {self.tello.get_battery()}%")

            # Desliga stream anterior para limpar o buffer do drone
            try:
                self.tello.streamoff()
                time.sleep(0.5)
            except Exception:
                pass

            logging.info("Ativando stream de vídeo da câmera (streamon)...")
            self.tello.streamon()
            time.sleep(1.5)

            # Uso do '@' antes do IP/porta é essencial no FFMPEG do Windows
            # para bind de portas UDP sem bloqueio de socket
            endereco_udp = "udp://@0.0.0.0:11111?overrun_nonfatal=1&fifo_size=50000000"
            logging.info("Abrindo captura de vídeo na porta UDP 11111...")
            
            cap = cv2.VideoCapture(endereco_udp, cv2.CAP_FFMPEG)

            if not cap.isOpened():
                logging.error("Não foi possível abrir a porta de vídeo UDP.")
                return

            logging.info("Stream ativo! Pressione 'q' para fechar ou 's' para salvar frame.")

            tentativas_vazias = 0

            while True:
                ret, frame = cap.read()

                if not ret or frame is None:
                    tentativas_vazias += 1
                    if tentativas_vazias > 50:
                        logging.warning("Sem sinal de vídeo. Verifique se há cabos Ethernet ativos no PC.")
                        break
                    time.sleep(0.05)
                    continue

                tentativas_vazias = 0  # Reseta o contador ao receber frame válido

                # Redimensiona para exibição fluida na estação base
                frame_exibicao = cv2.resize(frame, (720, 480))
                cv2.imshow("DJI Tello - Stream de Video (Edge Computing)", frame_exibicao)

                tecla = cv2.waitKey(1) & 0xFF
                if tecla == ord('q'):
                    logging.info("Encerramento solicitado pelo operador.")
                    break
                elif tecla == ord('s'):
                    cv2.imwrite("amostra_tello.jpg", frame)
                    logging.info("Frame salvo como 'amostra_tello.jpg'!")

        except Exception as e:
            logging.error(f"Erro no fluxo de vídeo: {e}")

        finally:
            logging.info("Encerrando conexões...")
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
            try:
                # Envia streamoff com tratamento silencioso para evitar log de WinError 6
                self.tello.streamoff()
            except Exception:
                pass
            logging.info("Teste de vídeo encerrado.")

if __name__ == "__main__":
    app = AnalisadorVideoTeste()
    app.testar_stream_ao_vivo()