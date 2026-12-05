"""Teste mínimo de vídeo: mostra a câmera do Tello em uma janela do OpenCV.

Example:
    Com o computador conectado à rede Wi-Fi do Tello::

        python stream_video.py

    Pressione Q para encerrar.
"""

import cv2
from djitellopy import tello

def processo_video(drone):
    """Exibe os quadros da câmera até o operador pressionar Q.

    Args:
        drone (djitellopy.Tello): drone já conectado e com a câmera ligada
            (``streamon``).

    Returns:
        None: ao sair, fecha a janela e encerra a conexão com ``drone.end()``.
    """
    while True:
        frame = drone.get_frame_read().frame
        cv2.imshow("Drone Video", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    drone.end()
    cv2.destroyAllWindows()
    drone.end()
def main():
    """Conecta ao drone, liga a câmera e inicia a exibição do vídeo.

    Returns:
        None
    """
    drone = tello.Tello()
    drone.connect()
    drone.streamon()
    processo_video(drone)

if __name__ == "__main__":
    main()
    


    