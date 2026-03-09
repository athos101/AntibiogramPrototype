import base64
import cv2
import numpy as np


# ── Paleta de cores BGR para anotação ────────────────────────────────────────
PALETTE = [
    ( 82,  82, 255),   # vermelho
    (255, 196,  82),   # azul claro
    ( 82, 255, 140),   # verde
    ( 82, 200, 255),   # amarelo
    (255,  82, 200),   # roxo
    ( 82, 140, 255),   # laranja
    (220, 255,  82),   # ciano
    (180,  82, 255),   # rosa
    (255, 255,  82),   # branco-amarelo
    ( 82, 255, 255),   # amarelo-verde
]


# ═══════════════════════════════════════════════════════════════════════════════
# ETAPA 1 — pré-processamento
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_image(image_bytes: bytes) -> dict:
    """
    Retorno:
        {
            'preprocessed_img' : b64  — resultado final do pipeline (exibido no front)
            'original_resized' : b64  — colorida redimensionada (canvas da etapa 2)
            'steps_img'        : b64  — grade 3×3 com cada etapa do pipeline
        }
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Não foi possível decodificar a imagem. Verifique o formato.")

    # ── 1. Resize ─────────────────────────────────────────────────────────────
    img = _resize_if_needed(img, max_dim=1200)

    # ── 2. Denoising NLM (condicional) ────────────────────────────────────────
    # Converte para gray antecipadamente para medir ruído
    gray_raw  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    noise_std = float(np.std(gray_raw))

    if noise_std > 20:
        # Non-Local Means: h=6 (força), templateWindowSize=7, searchWindowSize=21
        denoised = cv2.fastNlMeansDenoising(gray_raw, h=6,
                                             templateWindowSize=7,
                                             searchWindowSize=21)
    else:
        denoised = gray_raw   # já limpa o suficiente

    # ── 3. Grayscale já temos (denoised) ──────────────────────────────────────
    gray = denoised

    # ── 4. CLAHE — contraste local adaptativo ─────────────────────────────────
    clahe     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gray)

    # ── 5. Bilateral Filter ───────────────────────────────────────────────────
    # d proporcional à imagem; sigmas conservadores para não borrar bordas
    h_img, w_img = clahe_img.shape[:2]
    d = max(5, min(9, min(h_img, w_img) // 80))
    bilateral = cv2.bilateralFilter(clahe_img, d=d,
                                    sigmaColor=60, sigmaSpace=60)

    # ── 6. Morphological Close — fecha arcos interrompidos ────────────────────
    # Kernel elíptico 5×5 (pequeno o suficiente para não fundir círculos próximos)
    k_size  = max(3, min(h_img, w_img) // 120)
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    closed  = cv2.morphologyEx(bilateral, cv2.MORPH_CLOSE, kernel, iterations=1)

    # ── 7. Unsharp Mask ───────────────────────────────────────────────────────
    blur_um   = cv2.GaussianBlur(closed, (0, 0), sigmaX=2)
    sharpened = cv2.addWeighted(closed, 1.6, blur_um, -0.6, 0)

    # ── 8. Canny com thresholds automáticos ───────────────────────────────────
    # Mediana do histograma → thresholds adaptativos (método sigma)
    median     = float(np.median(sharpened))
    sigma      = 0.33
    t_low      = int(max(0,   (1.0 - sigma) * median))
    t_high     = int(min(255, (1.0 + sigma) * median))
    canny_img  = cv2.Canny(sharpened, t_low, t_high)

    # Dilata levemente o mapa Canny para conectar bordas próximas
    k_canny   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    canny_dil = cv2.dilate(canny_img, k_canny, iterations=1)

    # ── 9. Normalização final ─────────────────────────────────────────────────
    preprocessed = cv2.normalize(sharpened, None, 0, 255, cv2.NORM_MINMAX)

    # ── Grade de visualização 3×3 ─────────────────────────────────────────────
    steps_grid = _build_steps_grid(
        img, gray_raw, denoised,
        clahe_img, bilateral, closed,
        sharpened, canny_dil, preprocessed,
    )

    # ── Exibição do pré-processado com colormap para melhor leitura ───────────
    display = cv2.applyColorMap(preprocessed, cv2.COLORMAP_BONE)
    h_d, w_d = display.shape[:2]
    _draw_label_bar(
        display, h_d, w_d,
        "gray → NLM denoise → CLAHE → bilateral → morph close → unsharp → normalize"
    )

    return {
        'preprocessed_img': _encode_to_base64(display),
        'original_resized': _encode_to_base64(img),
        'steps_img':        _encode_to_base64(steps_grid),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ETAPA 2 — HoughCircles (dois passes + NMS)
# ═══════════════════════════════════════════════════════════════════════════════

def run_hough_on_preprocessed(preprocessed_b64: str, original_b64: str) -> dict:
    pre_bgr = _b64_to_cv2(preprocessed_b64)
    gray = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2GRAY)
    
    # ADICIONE ISTO: Blur extra para suavizar texturas bacterianas
    # O HoughCircles prefere bordas estruturais a bordas de textura.
    gray = cv2.GaussianBlur(gray, (7, 7), 1.5)

    canvas = _b64_to_cv2(original_b64)
    h, w = canvas.shape[:2]
    min_dim = min(h, w)

    # Passe A: Busca círculos muito bem definidos
    circles_a = _hough_pass(
        gray, min_dim,
        dp=1.0,
        param1=50,   
        param2=45,   # Aumentado de 30 para 45
        min_r_frac=1/40,
        max_r_frac=1/4,
    )
    
    # Passe B: Busca círculos menores (os discos de antibiótico)
    circles_b = _hough_pass(
        gray, min_dim,
        dp=1.1,
        param1=40,   
        param2=25,   # Ajustado para pegar os discos brancos menores
        min_r_frac=1/100,
        max_r_frac=1/15,
    )

    # ── Funde e aplica NMS ────────────────────────────────────────────────────
    all_circles = _merge_and_nms(circles_a, circles_b, overlap_thresh=0.55)
    count = len(all_circles)

    for i, (x, y, r) in enumerate(all_circles):
        _draw_circle(canvas, int(x), int(y), int(r), i)

    _draw_info_bar(canvas, h, w, count)

    return {
        'image':         _encode_to_base64(canvas),
        'circles_found': count,
        'message':       _build_message(count),
    }


# ── helpers privados ──────────────────────────────────────────────────────────

def _resize_if_needed(img, max_dim: int):
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img   = cv2.resize(img, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
    return img


def _b64_to_cv2(b64: str):
    data  = base64.b64decode(b64)
    nparr = np.frombuffer(data, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Falha ao decodificar imagem base64.")
    return img


def _hough_pass(gray, min_dim: int, dp: float, param1: float,
                param2: float, min_r_frac: float, max_r_frac: float):
    """Executa um passe do HoughCircles e retorna lista de (x, y, r) ou []."""
    result = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=max(20, min_dim // 10),
        param1=param1,
        param2=param2,
        minRadius=max(6, int(min_dim * min_r_frac)),
        maxRadius=int(min_dim * max_r_frac),
    )
    if result is None:
        return []
    return [(float(x), float(y), float(r)) for x, y, r in result[0]]


def _merge_and_nms(circles_a: list, circles_b: list,
                   overlap_thresh: float = 0.55) -> list:
    """
    Non-Maximum Suppression sobre dois conjuntos de círculos.

    Dois círculos são considerados duplicatas se a distância entre
    centros < overlap_thresh * (r1 + r2).  Mantemos o de maior raio
    (proxy para acumulador mais alto).
    """
    combined = circles_a + circles_b
    if not combined:
        return []

    # Ordena por raio decrescente (maior = mais confiável como proxy)
    combined = sorted(combined, key=lambda c: c[2], reverse=True)

    kept = []
    for cx, cy, cr in combined:
        suppressed = False
        for kx, ky, kr in kept:
            dist = np.hypot(cx - kx, cy - ky)
            if dist < overlap_thresh * (cr + kr):
                suppressed = True
                break
        if not suppressed:
            kept.append((cx, cy, cr))

    return kept


def _build_steps_grid(original, gray_raw, denoised,
                      clahe_img, bilateral, closed,
                      sharpened, canny_dil, preprocessed):
    """Grade 3×3 — todas as etapas do pipeline lado a lado."""
    LABELS = [
        "1. original",
        "2. grayscale",
        "3. NLM denoise",
        "4. CLAHE",
        "5. bilateral",
        "6. morph close",
        "7. unsharp mask",
        "8. canny (dil.)",
        "9. normalize",
    ]
    SRCS = [original, gray_raw, denoised,
            clahe_img, bilateral, closed,
            sharpened, canny_dil, preprocessed]

    TH, TW = 220, 293   # tile height / width → 3×293 = 879 px de largura

    tiles = []
    for src, label in zip(SRCS, LABELS):
        tile = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR) if len(src.shape) == 2 else src.copy()
        tile = cv2.resize(tile, (TW, TH), interpolation=cv2.INTER_AREA)

        overlay = tile.copy()
        cv2.rectangle(overlay, (0, TH - 26), (TW, TH), (10, 10, 16), -1)
        cv2.addWeighted(overlay, 0.80, tile, 0.20, 0, tile)
        cv2.putText(tile, label, (7, TH - 8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.42, (200, 215, 255), 1)
        tiles.append(tile)

    row1 = np.hstack(tiles[0:3])
    row2 = np.hstack(tiles[3:6])
    row3 = np.hstack(tiles[6:9])
    grid = np.vstack([row1, row2, row3])

    title_bar = np.full((34, grid.shape[1], 3), (16, 14, 12), dtype=np.uint8)
    cv2.putText(title_bar, "Pipeline de Pre-processamento  (9 etapas)", (10, 22),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (180, 200, 255), 1)
    return np.vstack([title_bar, grid])


def _draw_circle(img, x: int, y: int, r: int, index: int):
    color = PALETTE[index % len(PALETTE)]
    # Halo suave (linha grossa transparente)
    overlay = img.copy()
    cv2.circle(overlay, (x, y), r + 2, color, 6)
    cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)
    # Contorno nítido
    cv2.circle(img, (x, y), r, color, 2)
    # Centro
    cv2.circle(img, (x, y), 4, color, -1)

    label      = str(index + 1)
    font       = cv2.FONT_HERSHEY_DUPLEX
    font_scale = max(0.45, min(1.2, r / 40))
    thickness  = max(1, int(r / 35))
    (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
    tx, ty = int(x - tw / 2), int(y + th / 2)
    cv2.putText(img, label, (tx + 2, ty + 2), font, font_scale, (0, 0, 0), thickness + 2)
    cv2.putText(img, label, (tx,     ty),     font, font_scale, color,      thickness)


def _draw_label_bar(img, h: int, w: int, label: str):
    bar_h   = 40
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (20, 18, 15), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    cv2.putText(img, label, (12, h - 11),
                cv2.FONT_HERSHEY_DUPLEX, 0.42, (180, 200, 255), 1)


def _draw_info_bar(img, h: int, w: int, count: int):
    label   = f"{count} circulo{'s' if count != 1 else ''} detectado{'s' if count != 1 else ''}"
    bar_h   = 44
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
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
