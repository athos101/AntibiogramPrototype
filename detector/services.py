"""
services.py — lógica de detecção de círculos isolada das views.
Facilita testes unitários e reutilização.
"""
import base64
import cv2
import numpy as np


# Paleta de cores BGR para desenhar os círculos
PALETTE = [
    (82,  82,  255),   # vermelho
    (255, 196, 82),    # azul claro
    (82,  255, 140),   # verde
    (82,  200, 255),   # amarelo
    (255, 82,  200),   # roxo
    (82,  140, 255),   # laranja
    (220, 255, 82),    # ciano
    (180, 82,  255),   # rosa
]


def detect_circles_in_image(image_bytes: bytes) -> dict:
    """
    Recebe bytes de uma imagem, detecta círculos via HoughCircles
    e retorna um dicionário compatível com o cliente Flutter:

        {
            'image':         <str>  — JPEG anotado em base64,
            'circles_found': <int>  — quantidade de círculos,
            'message':       <str>  — mensagem descritiva,
        }

    Lança ValueError se a imagem for inválida.
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Não foi possível decodificar a imagem. Verifique o formato.")

    img = _resize_if_needed(img, max_dim=1200)
    h, w = img.shape[:2]

    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    circles = _run_hough(blurred, h, w)

    result = img.copy()
    count  = 0

    if circles is not None:
        circles = np.uint16(np.around(circles))
        count   = len(circles[0])
        for i, (x, y, r) in enumerate(circles[0]):
            _draw_circle(result, x, y, r, i)

    _draw_info_bar(result, h, w, count)

    image_b64 = _encode_to_base64(result)
    message   = _build_message(count)

    return {
        'image':         image_b64,
        'circles_found': count,
        'message':       message,
    }


# ── helpers privados ──────────────────────────────────────────────────────────

def _resize_if_needed(img, max_dim: int):
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


def _run_hough(blurred, h: int, w: int):
    min_dim = min(h, w)
    return cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dim // 8,
        param1=80,
        param2=35,
        minRadius=max(10, min_dim // 40),
        maxRadius=min_dim // 3,
    )


def _draw_circle(img, x: int, y: int, r: int, index: int):
    color = PALETTE[index % len(PALETTE)]

    # Contorno
    cv2.circle(img, (x, y), r, color, 3)
    # Centro
    cv2.circle(img, (x, y), 4, color, -1)

    # Número
    label      = str(index + 1)
    font       = cv2.FONT_HERSHEY_DUPLEX
    font_scale = max(0.5, r / 50)
    thickness  = max(1, int(r / 30))
    (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
    tx = int(x - tw / 2)
    ty = int(y + th / 2)

    # Sombra
    cv2.putText(img, label, (tx + 2, ty + 2), font, font_scale, (0, 0, 0), thickness + 2)
    # Texto
    cv2.putText(img, label, (tx, ty),         font, font_scale, color,      thickness)


def _draw_info_bar(img, h: int, w: int, count: int):
    bar_h   = 44
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

    label = f"{count} circulo{'s' if count != 1 else ''} detectado{'s' if count != 1 else ''}"
    cv2.putText(img, label, (14, h - 13),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (200, 220, 255), 1)


def _encode_to_base64(img) -> str:
    _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return base64.b64encode(buffer).decode('utf-8')


def _build_message(count: int) -> str:
    if count == 0:
        return "Nenhum círculo foi detectado na imagem."
    if count == 1:
        return "1 círculo detectado com sucesso."
    return f"{count} círculos detectados com sucesso."
