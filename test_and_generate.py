"""
=============================================================================
TESTS Y GENERADOR DE IMÁGENES SINTÉTICAS
=============================================================================
Genera imágenes de prueba con dígitos de 7 segmentos y valida el detector.
Útil para ajustar parámetros sin necesidad de una báscula física.
=============================================================================
"""

import cv2
import numpy as np
import sys
from seven_segment_detector import (
    SevenSegmentDetector, PreprocessConfig, DetectionConfig,
    SEGMENT_MAP, SEGMENT_POSITIONS
)


# ─────────────────────────────────────────────
# GENERADOR DE IMÁGENES SINTÉTICAS
# ─────────────────────────────────────────────

# Patrón de segmentos para cada dígito: (a, b, c, d, e, f, g)
DIGIT_PATTERNS = {v: k for k, v in SEGMENT_MAP.items()}


def draw_seven_segment_digit(
    canvas: np.ndarray,
    x: int, y: int,
    width: int, height: int,
    digit: int,
    color_on=(0, 220, 0),      # Color segmento encendido
    color_off=(20, 20, 20),    # Color segmento apagado
    thickness: int = 6
):
    """
    Dibuja un dígito de 7 segmentos en el canvas.
    
    Argumentos:
        canvas  : imagen donde dibujar
        x, y    : esquina superior izquierda
        width, height : dimensiones del dígito
        digit   : número 0-9
        color_on/off  : colores BGR
        thickness     : grosor de los segmentos
    """
    segments = DIGIT_PATTERNS.get(digit, (0,) * 7)

    def seg_pts(x1p, y1p, x2p, y2p):
        return (
            (int(x + x1p * width), int(y + y1p * height)),
            (int(x + x2p * width), int(y + y2p * height))
        )

    for i, (pos, is_on) in enumerate(zip(SEGMENT_POSITIONS, segments)):
        p1, p2 = seg_pts(*pos)
        color = color_on if is_on else color_off
        cv2.rectangle(canvas, p1, p2, color, -1)


def generate_display_image(
    number: str,
    width: int = 640,
    height: int = 160,
    bg_color=(10, 10, 10),
    noise_level: int = 0,
    blur: int = 0,
    angle: float = 0.0,
) -> np.ndarray:
    """
    Genera una imagen sintética de un display de 7 segmentos.
    
    Args:
        number      : string de dígitos a mostrar (ej. "1234")
        width/height: tamaño de la imagen
        bg_color    : color de fondo (BGR)
        noise_level : 0-50, nivel de ruido gaussiano
        blur        : 0-5, desenfoque
        angle       : rotación en grados
    
    Returns:
        Imagen BGR con el display simulado
    """
    img = np.full((height, width, 3), bg_color, dtype=np.uint8)

    n = len(number)
    if n == 0:
        return img

    pad_x = int(width * 0.05)
    pad_y = int(height * 0.1)
    total_w = width - 2 * pad_x
    total_h = height - 2 * pad_y
    digit_w = int(total_w / n * 0.8)
    digit_h = total_h
    spacing = int(total_w / n)

    for i, ch in enumerate(number):
        if not ch.isdigit():
            continue
        d = int(ch)
        dx = pad_x + i * spacing + (spacing - digit_w) // 2
        dy = pad_y
        draw_seven_segment_digit(img, dx, dy, digit_w, digit_h, d)

    # Ruido gaussiano
    if noise_level > 0:
        noise = np.random.normal(0, noise_level, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Desenfoque
    if blur > 0:
        k = blur * 2 + 1
        img = cv2.GaussianBlur(img, (k, k), 0)

    # Rotación
    if angle != 0.0:
        cx, cy = width // 2, height // 2
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        img = cv2.warpAffine(img, M, (width, height),
                              borderValue=bg_color)

    return img


# ─────────────────────────────────────────────
# TESTS AUTOMÁTICOS
# ─────────────────────────────────────────────

def test_single_digit_mapping():
    """Verifica que el mapa de segmentos cubre todos los dígitos 0-9."""
    print("\n[TEST] Mapa de segmentos...")
    expected = set(range(10))
    found = set(SEGMENT_MAP.values())
    missing = expected - found
    if missing:
        print(f"  [X] Faltan dígitos: {missing}")
        return False
    print(f"  [OK] Todos los dígitos 0-9 mapeados ({len(SEGMENT_MAP)} patrones)")
    return True


def test_synthetic_detection(show: bool = True):
    """
    Genera imágenes sintéticas y prueba el detector.
    Devuelve porcentaje de aciertos.
    """
    print("\n[TEST] Detección en imágenes sintéticas...")

    detector = SevenSegmentDetector(
        pre_cfg=PreprocessConfig(use_adaptive=False, dark_digits=False, use_clahe=False),  # Otsu mejor para sintéticas, LEDs
        det_cfg=DetectionConfig(segment_threshold=0.10),
    )

    test_cases = [
        ("1234", 640, 160),
        ("0000", 400, 120),
        ("9876", 640, 160),
        ("5",    200, 160),
        ("42",   320, 160),
    ]

    correct = 0
    total = len(test_cases)

    for number, w, h in test_cases:
        img = generate_display_image(number, w, h, noise_level=5)
        result = detector.process_frame(img)
        detected = result["number"] or "N/A"

        ok = detected == number
        if ok:
            correct += 1
        symbol = "OK" if ok else "X"
        print(f"  {symbol} Esperado: {number:6s} | Detectado: {detected:6s} | "
              f"Confianza: {result['confidence']:.0%}")

        if show:
            # Añadir texto de resultado
            label = f"Esperado:{number} | Det:{detected}"
            disp = img.copy()
            cv2.putText(disp, label, (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if ok else (0, 0, 255), 1)
            cv2.imshow(f"Test: {number}", disp)

    accuracy = correct / total * 100
    print(f"\n  Resultado: {correct}/{total} correctos ({accuracy:.0f}%)")

    if show:
        print("  Presiona cualquier tecla para continuar...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return accuracy


def test_robustness(show: bool = True):
    """Prueba robustez ante ruido, desenfoque e inclinación."""
    print("\n[TEST] Robustez ante degradaciones...")

    detector = SevenSegmentDetector(
        pre_cfg=PreprocessConfig(use_adaptive=True, dark_digits=False, use_clahe=False),
        det_cfg=DetectionConfig(segment_threshold=0.12),
    )

    number = "1234"
    degradations = [
        ("Sin degradación",     0, 0, 0.0),
        ("Ruido leve",         15, 0, 0.0),
        ("Ruido moderado",     30, 0, 0.0),
        ("Desenfoque leve",     0, 1, 0.0),
        ("Desenfoque moderado", 5, 2, 0.0),
        ("Inclinación 5°",      0, 0, 5.0),
        ("Inclinación 10°",     0, 0, 10.0),
        ("Todo combinado",     15, 1, 5.0),
    ]

    for name, noise, blur, angle in degradations:
        img = generate_display_image(
            number, 640, 160,
            noise_level=noise, blur=blur, angle=angle
        )
        result = detector.process_frame(img)
        detected = result["number"] or "N/A"
        ok = detected == number
        symbol = "OK" if ok else "X"
        print(f"  {symbol} {name:30s} -> {detected:6s} (conf: {result['confidence']:.0%})")

        if show:
            cv2.imshow(f"Robustez: {name}", img)

    if show:
        print("  Presiona cualquier tecla para cerrar...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def generate_demo_image(save_path: str = "demo_display.png"):
    """Genera y guarda una imagen demo para probar el detector."""
    img = generate_display_image(
        "1234",
        width=800, height=200,
        bg_color=(5, 10, 5),
        noise_level=3,
    )
    cv2.imwrite(save_path, img)
    print(f"[DEMO] Imagen guardada en: {save_path}")
    print(f"       Prueba con: python seven_segment_detector.py --image {save_path}")
    return img


# ─────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Tests y generador de imágenes sintéticas"
    )
    parser.add_argument("--test", action="store_true",
                        help="Ejecutar tests automáticos")
    parser.add_argument("--demo", action="store_true",
                        help="Generar imagen demo")
    parser.add_argument("--number", type=str, default="1234",
                        help="Número a mostrar en demo")
    parser.add_argument("--no-show", action="store_true",
                        help="No mostrar ventanas gráficas")
    args = parser.parse_args()

    show = not args.no_show

    if args.demo or (not args.test and not args.demo):
        img = generate_display_image(
            args.number, 800, 200, noise_level=2
        )
        path = f"demo_{args.number}.png"
        cv2.imwrite(path, img)
        print(f"[DEMO] Imagen '{args.number}' guardada en: {path}")
        if show:
            cv2.imshow(f"Demo: {args.number}", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    if args.test:
        ok1 = test_single_digit_mapping()
        acc = test_synthetic_detection(show=show)
        test_robustness(show=show)

        print("\n" + "="*50)
        print(f"RESUMEN DE TESTS")
        print(f"  Mapa segmentos : {'OK' if ok1 else 'FALLO'}")
        print(f"  Detección      : {acc:.0f}% de acierto")
        print("="*50)
