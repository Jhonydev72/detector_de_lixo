"""Mede a taxa de bits do vídeo do DJI Tello na porta UDP 11111 (pendência da seção 3.3.2).

Uso (com a API do projeto DESLIGADA, pois só um programa pode usar as portas do Tello):
    python medir_bitrate_tello.py --segundos 60            # drone pousado, só o vídeo
    python medir_bitrate_tello.py --segundos 60 --voar     # decola, paira, mede e pousa

O script envia "command" e "streamon" pela porta 8889, conta os bytes que chegam na
porta 11111 em janelas de 1 s e grava bitrate_tello.csv. No fim, imprime a média, o
desvio-padrão, o mínimo e o máximo em Mbit/s, prontos para o texto da seção 3.3.2.
"""
import argparse, csv, socket, statistics, threading, time

TELLO = ('192.168.10.1', 8889)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--segundos', type=int, default=60)
    ap.add_argument('--voar', action='store_true', help='decolar antes de medir e pousar no fim')
    a = ap.parse_args()

    cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cmd.bind(('', 8889)); cmd.settimeout(10)
    vid = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    vid.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    vid.bind(('', 11111)); vid.settimeout(1)

    def send(c):
        cmd.sendto(c.encode(), TELLO)
        try:
            r = cmd.recv(1024).decode(errors='ignore').strip()
        except socket.timeout:
            r = 'sem resposta'
        print(f'{c} -> {r}')
        return r

    send('command'); print('bateria:', send('battery?'))
    send('streamon')
    parar = threading.Event()

    def heartbeat():  # evita o pouso automático após ~15 s sem comandos
        while not parar.wait(1.5):
            cmd.sendto(b'rc 0 0 0 0', TELLO)

    if a.voar:
        send('takeoff')
        threading.Thread(target=heartbeat, daemon=True).start()
    time.sleep(3)  # descarta o início do fluxo

    janelas, ini, acc, t_fim = [], time.time(), 0, time.time() + a.segundos
    while time.time() < t_fim:
        try:
            acc += len(vid.recv(65535))
        except socket.timeout:
            pass
        agora = time.time()
        if agora - ini >= 1.0:
            janelas.append(acc * 8 / (agora - ini) / 1e6)
            print(f'{len(janelas):3d} s  {janelas[-1]:.2f} Mbit/s')
            ini, acc = agora, 0
    parar.set()
    if a.voar: send('land')
    send('streamoff')

    with open('bitrate_tello.csv', 'w', newline='') as f:
        w = csv.writer(f, delimiter=';'); w.writerow(['segundo', 'mbit_s'])
        for i, v in enumerate(janelas, 1): w.writerow([i, f'{v:.3f}'.replace('.', ',')])
    if len(janelas) > 1:
        print(f'\nJanelas de 1 s: {len(janelas)}')
        print(f'Média: {statistics.mean(janelas):.2f} Mbit/s  DP: {statistics.stdev(janelas):.2f}'
              f'  mín.: {min(janelas):.2f}  máx.: {max(janelas):.2f}')


if __name__ == '__main__':
    main()
