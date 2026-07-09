"""
=============================================================================
SISTEMA DE RECONOCIMIENTO DE NÚMEROS EN DISPLAYS DE 7 SEGMENTOS
=============================================================================
Autor: Sistema experto en visión por computadora
Versión: 2.0
Descripción: Detecta y reconoce dígitos en displays de 7 segmentos (básculas,
             medidores, relojes digitales) usando OpenCV y análisis de segmentos.

ARQUITECTURA DEL SISTEMA:
  1. Captura de frames (webcam o imagen estática)
  2. Preprocesamiento (grises → blur → umbral → morfología)
  3. Detección del área del display (contornos + filtros)
  4. Corrección de perspectiva (homografía)
  5. Extracción de dígitos individuales
  6. Análisis de 7 segmentos por dígito
  7. Clasificación y mapeo a número
  8. Visualización en tiempo real
=============================================================================
"""

import cv2
import numpy as np
import time
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict

# ─────────────────────────────────────────────
# MAPEO DE SEGMENTOS A DÍGITOS
# ─────────────────────────────────────────────
#
#   Distribución de segmentos en un dígito:
#
#        ─── a ───
#       |         |
#       f         b
#       |         |
#        ─── g ───
#       |         |
#       e         c
#       |         |
#        ─── d ───
#
#   Índice: (a, b, c, d, e, f, g)
#           (0, 1, 2, 3, 4, 5, 6)

SEGMENT_MAP: Dict[Tuple[int, ...], int] = {
    (1, 1, 1, 1, 1, 1, 0): 0,
    (0, 1, 1, 0, 0, 0, 0): 1,
    (1, 1, 0, 1, 1, 0, 1): 2,
    (1, 1, 1, 1, 0, 0, 1): 3,
    (0, 1, 1, 0, 0, 1, 1): 4,
    (1, 0, 1, 1, 0, 1, 1): 5,
    (1, 0, 1, 1, 1, 1, 1): 6,
    (1, 1, 1, 0, 0, 0, 0): 7,
    (1, 1, 1, 1, 1, 1, 1): 8,
    (1, 1, 1, 1, 0, 1, 1): 9,
}

SEGMENT_POSITIONS = [
    (0.1, 0.00, 0.9, 0.15),   # a — horizontal superior
    (0.75, 0.05, 1.00, 0.50), # b — vertical derecha-arriba
    (0.75, 0.50, 1.00, 0.95), # c — vertical derecha-abajo
    (0.1, 0.85, 0.9, 1.00),   # d — horizontal inferior
    (0.00, 0.50, 0.25, 0.95), # e — vertical izquierda-abajo
    (0.00, 0.05, 0.25, 0.50), # f — vertical izquierda-arriba
    (0.1, 0.42, 0.9, 0.58),   # g — horizontal central
]

# Posiciones para MUESTREAR (reducidas para evitar solapamiento)
SAMPLING_POSITIONS = [
    (0.25, 0.02, 0.75, 0.13), # a
    (0.80, 0.20, 0.98, 0.40), # b
    (0.80, 0.60, 0.98, 0.80), # c
    (0.25, 0.87, 0.75, 0.98), # d
    (0.02, 0.60, 0.20, 0.80), # e
    (0.02, 0.20, 0.20, 0.40), # f
    (0.25, 0.46, 0.75, 0.54), # g
]

# ─────────────────────────────────────────────
# DATACLASSES DE CONFIGURACIÓN
# ─────────────────────────────────────────────

@dataclass
class PreprocessConfig:
    """Parámetros de preprocesamiento de imagen."""
    blur_kernel: int = 5          # Tamaño del kernel Gaussian Blur (impar)
    use_adaptive: bool = True     # True=adaptativo, False=Otsu
    adaptive_block: int = 11      # Tamaño del bloque para umbral adaptativo
    adaptive_c: int = 2           # Constante sustraída en umbral adaptativo
    morph_kernel: int = 3         # Tamaño del kernel morfológico
    morph_iterations: int = 1     # Iteraciones de erosión/dilatación
    use_clahe: bool = True        # Usar ecualización de histograma local
    clahe_clip: float = 2.0       # Contraste CLAHE (mejora iluminación)
    clahe_grid: int = 8           # Tamaño de cuadrícula CLAHE
    dark_digits: bool = True      # True=LCD (oscuro/claro), False=LED (claro/oscuro)
    shear_factor: float = 0.0     # Factor de inclinación (deskew) para displays en cursiva


@dataclass
class DetectionConfig:
    """Parámetros de detección de display y dígitos."""
    min_display_area: float = 0.01   # Área mínima del display (% de frame)
    max_display_area: float = 0.90   # Área máxima del display (% de frame)
    min_aspect_ratio: float = 1.5    # Ratio ancho/alto mínimo del display
    max_aspect_ratio: float = 10.0   # Ratio ancho/alto máximo del display
    digit_min_width: int = 5         # Ancho mínimo de un dígito en píxeles
    digit_min_height: int = 8        # Alto mínimo de un dígito en píxeles
    digit_aspect_min: float = 0.15   # Ratio ancho/alto mínimo de un dígito
    digit_aspect_max: float = 2.0    # Ratio ancho/alto máximo de un dígito
    segment_threshold: float = 0.15  # % de píxeles activos para segmento ON
    use_manual_roi: bool = True     # Usar ROI manual en lugar de detección automática
    manual_roi_x_pct: float = 0.4    # X del ROI manual (porcentaje 0-1)
    manual_roi_y_pct: float = 0.75    # Y del ROI manual (porcentaje 0-1)
    manual_roi_w_pct: float = 0.2    # Ancho del ROI manual (porcentaje 0-1)
    manual_roi_h_pct: float = 0.1    # Alto del ROI manual (porcentaje 0-1)


@dataclass
class StabilityConfig:
    """Parámetros de estabilización temporal."""
    history_size: int = 8         # Frames a recordar para promedio
    min_confidence: float = 0.6   # Confianza mínima para aceptar lectura
    stable_frames: int = 3        # Frames consecutivos iguales = estable


# ─────────────────────────────────────────────
# CLASE PRINCIPAL DEL DETECTOR
# ─────────────────────────────────────────────

class SevenSegmentDetector:
    """
    Detector completo de dígitos en displays de 7 segmentos.
    
    Flujo de procesamiento:
        frame → preprocess → detect_display → correct_perspective
              → extract_digits → analyze_segments → map_to_number
    """

    def __init__(
        self,
        pre_cfg: PreprocessConfig = None,
        det_cfg: DetectionConfig = None,
        sta_cfg: StabilityConfig = None,
        debug: bool = False,
    ):
        self.pre = pre_cfg or PreprocessConfig()
        self.det = det_cfg or DetectionConfig()
        self.sta = sta_cfg or StabilityConfig()
        self.debug = debug

        # Historial de lecturas para estabilidad temporal
        self._history: deque = deque(maxlen=self.sta.history_size)
        self._last_stable: str = ""
        self._stable_count: int = 0

        # CLAHE para mejorar contraste en condiciones de iluminación variable
        self._clahe = cv2.createCLAHE(
            clipLimit=self.pre.clahe_clip,
            tileGridSize=(self.pre.clahe_grid, self.pre.clahe_grid)
        )

        # Kernels morfológicos precalculados
        self._kern_close = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (self.pre.morph_kernel, self.pre.morph_kernel)
        )
        self._kern_open = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (self.pre.morph_kernel + 2, self.pre.morph_kernel + 2)
        )

        # Estadísticas de rendimiento
        self.fps: float = 0.0
        self._t_last = time.time()

    # ─── PASO 1: PREPROCESAMIENTO ─────────────────────────────────────────

    def preprocess(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convierte el frame a una imagen binaria limpia.
        
        Pipeline:
            RGB → Gris → CLAHE → Gaussian Blur → Umbral → Morfología
        
        Returns:
            (gray, binary): imagen en grises y versión binarizada
        """
        # 1) Convertir a escala de grises
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 2) Mejorar contraste con CLAHE (crucial para iluminación variable)
        if self.pre.use_clahe:
            gray = self._clahe.apply(gray)

        # 3) Reducir ruido con Gaussian Blur
        blurred = cv2.GaussianBlur(
            gray,
            (self.pre.blur_kernel, self.pre.blur_kernel),
            0
        )

        # 4) Umbralización
        thresh_type = cv2.THRESH_BINARY_INV if self.pre.dark_digits else cv2.THRESH_BINARY
        if self.pre.use_adaptive:
            # Adaptativo: mejor para iluminación no uniforme
            binary = cv2.adaptiveThreshold(
                blurred, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                thresh_type,
                self.pre.adaptive_block,
                self.pre.adaptive_c
            )
        else:
            # Otsu: mejor para iluminación uniforme
            _, binary = cv2.threshold(
                blurred, 0, 255,
                thresh_type + cv2.THRESH_OTSU
            )

        # 5) Operaciones morfológicas para limpiar ruido
        # Closing: cierra pequeños huecos en los segmentos
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._kern_close,
                                   iterations=self.pre.morph_iterations)
        # Opening: elimina pequeñas manchas de ruido
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self._kern_open,
                                   iterations=self.pre.morph_iterations)

        return gray, binary

    # ─── PASO 2: DETECCIÓN DEL DISPLAY ───────────────────────────────────

    def detect_display(
        self, gray: np.ndarray, frame_shape: Tuple[int, int, int]
    ) -> Optional[np.ndarray]:
        """
        Localiza el rectángulo del display digital en la imagen.
        
        Estrategia:
            1. Encontrar contornos externos sobre una imagen binaria aislada del display
            2. Filtrar por área (ni muy pequeño ni todo el frame)
            3. Filtrar por relación de aspecto (display es más ancho que alto)
            4. Seleccionar el candidato más confiable
        
        Returns:
            Contorno del display (4 puntos) o None si no se detecta.
        """
        h, w = frame_shape[:2]
        frame_area = h * w

        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        # Si dark_digits es True, el display es brillante (LCD con luz de fondo). Si False, el display es oscuro.
        thresh_type = cv2.THRESH_BINARY if self.pre.dark_digits else cv2.THRESH_BINARY_INV
        _, binary_disp = cv2.threshold(blurred, 0, 255, thresh_type + cv2.THRESH_OTSU)

        # Encontrar contornos externos
        contours, _ = cv2.findContours(
            binary_disp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        best_contour = None
        best_score = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)

            # Filtro de área
            if not (self.det.min_display_area * frame_area < area <
                    self.det.max_display_area * frame_area):
                continue

            # Aproximar a polígono
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

            # Obtener bounding rect para ratio de aspecto
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bh == 0:
                continue
            aspect = bw / bh

            # Filtro de aspecto: displays son rectangulares horizontales
            if not (self.det.min_aspect_ratio <= aspect <= self.det.max_aspect_ratio):
                continue

            # Puntaje: preferimos contornos grandes y cuadriláteros
            score = area * (1.0 if len(approx) == 4 else 0.7)
            if score > best_score:
                best_score = score
                best_contour = cnt

        return best_contour

    # ─── PASO 3: CORRECCIÓN DE PERSPECTIVA ───────────────────────────────

    def correct_perspective(
        self, frame: np.ndarray, contour: np.ndarray
    ) -> np.ndarray:
        """
        Corrige la perspectiva para obtener una vista frontal del display.
        
        Usa transformación homográfica para "enderezar" el display aunque
        la cámara esté inclinada.
        
        Returns:
            Imagen recortada y corregida del display.
        """
        x, y, w, h = cv2.boundingRect(contour)

        # Intentar corrección de perspectiva con polígono de 4 puntos
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float32)

            # Ordenar puntos: [top-left, top-right, bottom-right, bottom-left]
            pts = self._order_points(pts)

            # Calcular dimensiones del resultado
            dst_w = max(
                np.linalg.norm(pts[1] - pts[0]),
                np.linalg.norm(pts[2] - pts[3])
            )
            dst_h = max(
                np.linalg.norm(pts[3] - pts[0]),
                np.linalg.norm(pts[2] - pts[1])
            )
            dst_w, dst_h = int(dst_w), int(dst_h)

            if dst_w > 0 and dst_h > 0:
                dst_pts = np.array([
                    [0, 0], [dst_w - 1, 0],
                    [dst_w - 1, dst_h - 1], [0, dst_h - 1]
                ], dtype=np.float32)

                M = cv2.getPerspectiveTransform(pts, dst_pts)
                warped = cv2.warpPerspective(frame, M, (dst_w, dst_h))
                return warped

        # Fallback: recorte simple sin corrección de perspectiva
        padding = 5
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame.shape[1], x + w + padding)
        y2 = min(frame.shape[0], y + h + padding)
        return frame[y1:y2, x1:x2]

    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        """Ordena 4 puntos: top-left, top-right, bottom-right, bottom-left."""
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]   # top-left: menor suma
        rect[2] = pts[np.argmax(s)]   # bottom-right: mayor suma
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # top-right: menor diferencia
        rect[3] = pts[np.argmax(diff)]  # bottom-left: mayor diferencia
        return rect

    # ─── PASO 4: EXTRACCIÓN DE DÍGITOS ───────────────────────────────────

    def extract_digits(
        self, display_img: np.ndarray
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Segmenta el display en dígitos individuales.
        
        Estrategia:
            1. Convertir display a binario
            2. Proyección horizontal (suma de columnas) para hallar separaciones
            3. Encontrar contornos de cada dígito y ordenar de izquierda a derecha
        
        Returns:
            Lista de (imagen_dígito, (x, y, w, h)) ordenados por posición.
        """
        # Preprocesar el display recortado
        gray = cv2.cvtColor(display_img, cv2.COLOR_BGR2GRAY) \
               if len(display_img.shape) == 3 else display_img
        if self.pre.use_clahe:
            gray = self._clahe.apply(gray)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)

        thresh_type = cv2.THRESH_BINARY_INV if self.pre.dark_digits else cv2.THRESH_BINARY
        if self.pre.use_adaptive:
            binary = cv2.adaptiveThreshold(
                blurred, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                thresh_type,
                self.pre.adaptive_block,
                self.pre.adaptive_c
            )
        else:
            _, binary = cv2.threshold(
                blurred, 0, 255,
                thresh_type + cv2.THRESH_OTSU
            )

        dh, dw = display_img.shape[:2]
        display_area = dh * dw

        # Limpiar bordes exteriores para evitar contornos parásitos del marco del display o la caja de calibración
        margin_y = max(2, int(dh * 0.08))
        margin_x = max(2, int(dw * 0.08))
        binary[0:margin_y, :] = 0
        binary[-margin_y:, :] = 0
        binary[:, 0:margin_x] = 0
        binary[:, -margin_x:] = 0

        # Conectar segmentos SOLO verticalmente (dentro de un mismo dígito)
        # kw pequeño: no fusionar dígitos entre sí horizontalmente
        # kh moderado: unir segmentos del mismo dígito
        kw = max(2, int(dw * 0.008))   # muy estrecho: no cruza entre dígitos
        kh = max(3, int(dh * 0.10))    # moderado: une segmentos del mismo dígito
        kernel_connect = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        connected = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_connect)

        # Encontrar contornos de cada dígito
        contours, _ = cv2.findContours(
            connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)

            # Filtros dimensionales
            if w < self.det.digit_min_width or h < self.det.digit_min_height:
                continue

            # Descartar contornos que son casi todo el display (marco/borde)
            if w > 0.90 * dw:
                continue

            aspect = w / h
            if aspect < 0.15:
                # Es un dígito muy estrecho (1) o signo negativo. Pasará el filtro.
                pass
            elif not (self.det.digit_aspect_min <= aspect <= self.det.digit_aspect_max):
                continue

            # El dígito debe ocupar al menos 25% de la altura del display
            # Esto evita detectar puntos o unidades pequeñas (como 'g' de gramos)
            if h < 0.25 * dh:
                continue

            candidates.append((cnt, (x, y, w, h)))

        # Filtrar candidatos por altura relativa al candidato más alto (filtra puntos, colones y pequeños ruidos)
        digits = []
        if candidates:
            max_height = max(bbox[3] for _, bbox in candidates)
            height_threshold = 0.65 * max_height
            for cnt, (x, y, w, h) in candidates:
                if h >= height_threshold:
                    pad = 2
                    x1 = max(0, x - pad)
                    y1 = max(0, y - pad)
                    x2 = min(dw, x + w + pad)
                    y2 = min(dh, y + h + pad)

                    digit_roi = display_img[y1:y2, x1:x2]
                    binary_roi = binary[y1:y2, x1:x2]
                    digits.append((digit_roi, binary_roi, (x, y, w, h)))

        # Ordenar de izquierda a derecha
        digits.sort(key=lambda d: d[2][0])
        return digits

    # ─── PASO 5: ANÁLISIS DE SEGMENTOS ───────────────────────────────────

    def analyze_segments(self, binary: np.ndarray) -> Tuple[int, ...]:
        """
        Determina cuáles de los 7 segmentos están encendidos.
        
        Para cada región de segmento, calcula la densidad de píxeles activos
        y compara con el umbral para decidir ON/OFF.
        
        Returns:
            Tupla de 7 valores (0/1): (a, b, c, d, e, f, g)
        """
        h, w = binary.shape
        segments = []

        for (x1p, y1p, x2p, y2p) in SAMPLING_POSITIONS:
            # Convertir porcentajes a píxeles
            x1 = int(x1p * w)
            y1 = int(y1p * h)
            x2 = int(x2p * w)
            y2 = int(y2p * h)

            # Extraer región del segmento
            region = binary[y1:y2, x1:x2]
            if region.size == 0:
                segments.append(0)
                continue

            # Calcular densidad de píxeles activos
            density = np.count_nonzero(region) / region.size
            segments.append(1 if density > self.det.segment_threshold else 0)

        return tuple(segments)

    # ─── PASO 6: MAPEO DE SEGMENTOS A DÍGITO ─────────────────────────────

    def map_segments_to_digit(
        self, segments: Tuple[int, ...]
    ) -> Tuple[Optional[int], float]:
        """
        Convierte el patrón de segmentos al dígito más probable.
        
        Usa distancia de Hamming para tolerancia a errores: si el patrón
        no coincide exactamente, busca el más cercano.
        
        Returns:
            (dígito, confianza) — confianza entre 0.0 y 1.0
        """
        if segments in SEGMENT_MAP:
            return SEGMENT_MAP[segments], 1.0

        # Búsqueda por mínima distancia de Hamming
        best_digit = None
        best_distance = 8  # máximo posible + 1
        seg_arr = np.array(segments)

        for pat, digit in SEGMENT_MAP.items():
            pat_arr = np.array(pat)
            dist = int(np.sum(seg_arr != pat_arr))
            if dist < best_distance:
                best_distance = dist
                best_digit = digit

        # Convertir distancia a confianza
        confidence = max(0.0, 1.0 - best_distance / 7.0)
        if confidence < self.sta.min_confidence:
            return None, confidence

        return best_digit, confidence

    # ─── PIPELINE COMPLETO ───────────────────────────────────────────────

    def process_frame(
        self, frame: np.ndarray
    ) -> Dict:
        """
        Ejecuta el pipeline completo en un frame.
        
        Returns:
            Diccionario con todos los resultados y datos de diagnóstico.
        """
        result = {
            "number": None,         # Número detectado como string
            "confidence": 0.0,      # Confianza promedio
            "digits": [],           # Lista de dígitos individuales
            "display_found": False, # Si se encontró el display
            "stable": False,        # Si la lectura es estable
            "binary": None,         # Imagen binaria para debug
            "display_rect": None,   # Bounding rect del display
            "fps": self.fps,
        }

        # ─ Actualizar FPS ─
        now = time.time()
        self.fps = 1.0 / max(now - self._t_last, 1e-6)
        self._t_last = now

        # ─ Paso 1: Preprocesamiento ─
        gray, binary = self.preprocess(frame)
        result["binary"] = binary

        # ─ Paso 2: Detectar display ─
        if self.det.use_manual_roi:
            fh, fw = frame.shape[:2]
            x = int(self.det.manual_roi_x_pct * fw)
            y = int(self.det.manual_roi_y_pct * fh)
            w = int(self.det.manual_roi_w_pct * fw)
            h = int(self.det.manual_roi_h_pct * fh)
            x = max(0, min(x, fw - 1))
            y = max(0, min(y, fh - 1))
            w = max(1, min(w, fw - x))
            h = max(1, min(h, fh - y))
            display_cnt = np.array([[[x, y]], [[x+w, y]], [[x+w, y+h]], [[x, y+h]]], dtype=np.int32)
        else:
            display_cnt = self.detect_display(gray, frame.shape)
            if display_cnt is None:
                # Fallback a frame entero si no se encuentra un display
                h, w = frame.shape[:2]
                display_cnt = np.array([[[0, 0]], [[w-1, 0]], [[w-1, h-1]], [[0, h-1]]], dtype=np.int32)

        result["display_found"] = True
        result["display_rect"] = cv2.boundingRect(display_cnt)

        # ─ Paso 3: Corrección de perspectiva ─
        display_img = self.correct_perspective(frame, display_cnt)
        if display_img.size == 0:
            return result

        # ─ Paso 3b: Corrección de inclinación (Deskew / Shear) ─
        if self.pre.shear_factor != 0.0:
            dh, dw = display_img.shape[:2]
            sf = self.pre.shear_factor
            M = np.float32([[1, sf, -sf * dh / 2.0], [0, 1, 0]])
            display_img = cv2.warpAffine(display_img, M, (dw, dh), borderMode=cv2.BORDER_REPLICATE)

        # ─ Paso 4: Extraer dígitos ─
        digits_data = self.extract_digits(display_img)
        if not digits_data:
            self._update_history(None)
            return result

        # ─ Pasos 5-6: Analizar segmentos y mapear ─
        number_str = ""
        total_conf = 0.0
        digits_result = []

        for digit_img, binary_roi, bbox in digits_data:
            if binary_roi.size == 0:
                continue
            
            x, y, w, h = bbox
            aspect = w / h
            if aspect < 0.30:
                segments = (0, 1, 1, 0, 0, 0, 0)
                digit = 1
                conf = 1.0
            else:
                segments = self.analyze_segments(binary_roi)
                digit, conf = self.map_segments_to_digit(segments)
                
            digits_result.append({
                "digit": digit,
                "confidence": conf,
                "segments": segments,
                "bbox": bbox,
                "image": digit_img,
            })
            if digit is not None:
                number_str += str(digit)
            else:
                number_str += "?"
            total_conf += conf

        result["digits"] = digits_result
        if digits_result:
            result["confidence"] = total_conf / len(digits_result)

        if "?" not in number_str and number_str:
            result["number"] = number_str

        # ─ Estabilidad temporal ─
        is_stable = self._update_history(result["number"])
        result["stable"] = is_stable
        if is_stable:
            result["number"] = self._last_stable

        result["fps"] = self.fps
        return result

    def _update_history(self, reading: Optional[str]) -> bool:
        """Actualiza historial y determina si la lectura es estable."""
        self._history.append(reading)
        if reading is None:
            self._stable_count = 0
            return False

        if reading == self._last_stable:
            self._stable_count += 1
        else:
            self._stable_count = 1
            self._last_stable = reading

        return self._stable_count >= self.sta.stable_frames


# ─────────────────────────────────────────────
# VISUALIZADOR
# ─────────────────────────────────────────────

class Visualizer:
    """Renderiza los resultados sobre el frame de video."""

    # Paleta de colores (BGR)
    COLOR_GREEN  = (0, 230, 80)
    COLOR_YELLOW = (0, 220, 240)
    COLOR_RED    = (0, 60, 240)
    COLOR_BLUE   = (230, 100, 0)
    COLOR_WHITE  = (255, 255, 255)
    COLOR_BLACK  = (0, 0, 0)
    COLOR_GRAY   = (160, 160, 160)

    def draw(self, frame: np.ndarray, result: Dict) -> np.ndarray:
        """Dibuja todos los overlays sobre el frame."""
        vis = frame.copy()

        # HUD: FPS
        self._draw_hud(vis, result)

        if not result["display_found"]:
            self._draw_message(vis, "Buscando display...", self.COLOR_YELLOW)
            return vis

        # Contorno del display
        x, y, w, h = result["display_rect"]
        color = self.COLOR_GREEN if result["stable"] else self.COLOR_YELLOW
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)

        # Número detectado
        number = result["number"] or "---"
        conf = result["confidence"]
        self._draw_number(vis, number, conf, result["stable"], (x, y, w, h))

        return vis

    def _draw_hud(self, img: np.ndarray, result: Dict):
        """Dibuja info de FPS y estado en la esquina."""
        fps = result.get("fps", 0)
        label = f"FPS: {fps:.1f}"
        cv2.putText(img, label, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_WHITE, 1,
                    cv2.LINE_AA)

        status = "ESTABLE" if result.get("stable") else "DETECTANDO"
        sc = self.COLOR_GREEN if result.get("stable") else self.COLOR_YELLOW
        cv2.putText(img, status, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, sc, 1, cv2.LINE_AA)

    def _draw_message(self, img: np.ndarray, msg: str, color: tuple):
        h, w = img.shape[:2]
        cv2.putText(img, msg, (w // 2 - 120, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

    def _draw_number(
        self, img: np.ndarray, number: str,
        confidence: float, stable: bool,
        rect: Tuple[int, int, int, int]
    ):
        x, y, w, h = rect
        img_h, img_w = img.shape[:2]

        # Fondo semitransparente debajo del número
        overlay = img.copy()
        box_y = max(0, y - 60)
        cv2.rectangle(overlay, (x, box_y), (x + w, y), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

        # Texto del número
        font_scale = max(1.0, w / 150)
        color = self.COLOR_GREEN if stable else self.COLOR_YELLOW
        cv2.putText(img, number,
                    (x + 6, max(40, y - 10)),
                    cv2.FONT_HERSHEY_DUPLEX, font_scale,
                    color, 2, cv2.LINE_AA)

        # Barra de confianza
        bar_x = x
        bar_y = y + h + 8
        bar_w = w
        bar_h = 8
        if bar_y + bar_h < img_h:
            cv2.rectangle(img, (bar_x, bar_y),
                          (bar_x + bar_w, bar_y + bar_h),
                          self.COLOR_GRAY, -1)
            fill = int(confidence * bar_w)
            fill_col = self.COLOR_GREEN if confidence > 0.75 else self.COLOR_YELLOW
            cv2.rectangle(img, (bar_x, bar_y),
                          (bar_x + fill, bar_y + bar_h),
                          fill_col, -1)
            cv2.putText(img, f"{confidence:.0%}",
                        (bar_x + bar_w + 5, bar_y + bar_h),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        self.COLOR_WHITE, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
# MODO WEBCAM
# ─────────────────────────────────────────────

def run_webcam(detector: SevenSegmentDetector, camera_index: int = 0):
    """
    Ejecuta el detector en tiempo real con la webcam.
    
    Controles:
        q / ESC  → Salir
        s        → Guardar captura
        d        → Toggle modo debug
        +/-      → Ajustar umbral de segmento
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir la cámara {camera_index}")
        sys.exit(1)

    # Configurar resolución
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    vis = Visualizer()
    show_binary = False
    frame_count = 0

    print("\n[INFO] Controles:")
    print("  q / ESC → Salir")
    print("  s       → Guardar captura")
    print("  b       → Toggle imagen binaria")
    print("  +/-     → Ajustar sensibilidad de segmentos\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame no recibido, reintentando...")
            time.sleep(0.1)
            continue

        result = detector.process_frame(frame)
        frame_count += 1

        # Construir display
        annotated = vis.draw(frame, result)

        if show_binary and result["binary"] is not None:
            binary_bgr = cv2.cvtColor(result["binary"], cv2.COLOR_GRAY2BGR)
            # Redimensionar para mostrar al lado
            h = min(annotated.shape[0], 300)
            binary_resized = cv2.resize(binary_bgr, (int(h * binary_bgr.shape[1] / binary_bgr.shape[0]), h))
            # Stack horizontal si cabe
            if binary_resized.shape[1] + annotated.shape[1] < 1920:
                # Ajustar alturas
                bh = binary_resized.shape[0]
                ah = annotated.shape[0]
                if bh != ah:
                    binary_resized = cv2.resize(binary_resized, (binary_resized.shape[1], ah))
                combined = np.hstack([annotated, binary_resized])
                cv2.imshow("7-Segment Detector | BINARIO", combined)
            else:
                cv2.imshow("7-Segment Detector", annotated)
                cv2.imshow("Imagen Binaria", result["binary"])
        else:
            cv2.imshow("7-Segment Detector", annotated)

        # Log periódico
        if result["number"] and frame_count % 30 == 0:
            print(f"[LECTURA] Número: {result['number']} | "
                  f"Confianza: {result['confidence']:.1%} | "
                  f"FPS: {result['fps']:.1f} | "
                  f"Estable: {result['stable']}")

        # Teclas
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):  # q o ESC
            break
        elif key == ord('s'):
            fname = f"captura_{int(time.time())}.png"
            cv2.imwrite(fname, annotated)
            print(f"[GUARDADO] {fname}")
        elif key == ord('b'):
            show_binary = not show_binary
        elif key == ord('+'):
            detector.det.segment_threshold = min(0.5, detector.det.segment_threshold + 0.02)
            print(f"[CONFIG] Umbral segmento: {detector.det.segment_threshold:.2f}")
        elif key == ord('-'):
            detector.det.segment_threshold = max(0.05, detector.det.segment_threshold - 0.02)
            print(f"[CONFIG] Umbral segmento: {detector.det.segment_threshold:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Detector cerrado.")


# ─────────────────────────────────────────────
# MODO IMAGEN ESTÁTICA
# ─────────────────────────────────────────────

def run_image(detector: SevenSegmentDetector, image_path: str):
    """
    Procesa una imagen estática y muestra los resultados.
    """
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] No se pudo cargar la imagen: {image_path}")
        sys.exit(1)

    print(f"[INFO] Procesando imagen: {image_path}")
    result = detector.process_frame(frame)

    vis = Visualizer()
    annotated = vis.draw(frame, result)

    print("\n" + "="*50)
    print("RESULTADOS")
    print("="*50)
    print(f"  Display encontrado : {result['display_found']}")
    print(f"  Número detectado   : {result['number'] or 'N/A'}")
    print(f"  Confianza          : {result['confidence']:.1%}")
    for i, d in enumerate(result["digits"]):
        print(f"  Dígito {i+1}: {d['digit']} | conf={d['confidence']:.2f} | "
              f"segs={d['segments']}")
    print("="*50 + "\n")

    # Mostrar resultado
    cv2.imshow("Resultado", annotated)
    if result["binary"] is not None:
        cv2.imshow("Imagen Binaria", result["binary"])

    print("Presiona cualquier tecla para cerrar...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Detector de números en displays de 7 segmentos"
    )
    parser.add_argument("--image", type=str, default=None,
                        help="Ruta a imagen estática (si no se especifica, usa webcam)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Índice de la cámara (default: 0)")
    parser.add_argument("--debug", action="store_true",
                        help="Activar modo debug")
    parser.add_argument("--adaptive", action="store_true", default=True,
                        help="Usar umbral adaptativo (recomendado)")
    parser.add_argument("--threshold", type=float, default=0.15,
                        help="Umbral de densidad de segmento (0.0-1.0)")
    parser.add_argument("--shear", type=float, default=0.0,
                        help="Factor de inclinación (deskew) para displays en cursiva")
    parser.add_argument("--config", type=str, default="calibration.json",
                        help="Ruta a archivo de configuración JSON (default: calibration.json)")
    args = parser.parse_args()

    # Cargar configuración desde JSON si existe
    cfg = {}
    import os
    import json
    if os.path.exists(args.config):
        try:
            with open(args.config, 'r') as f:
                cfg = json.load(f)
                print(f"[INFO] Configuración cargada desde {args.config}")
        except Exception as e:
            print(f"[WARN] No se pudo cargar la configuración: {e}")

    # Crear detector con configuración
    pre_cfg = PreprocessConfig(
        blur_kernel=cfg.get("blur_kernel", 5),
        use_adaptive=cfg.get("use_adaptive", args.adaptive),
        adaptive_block=cfg.get("adaptive_block", 11) | 1,
        adaptive_c=cfg.get("adaptive_c", 2),
        morph_kernel=cfg.get("morph_kernel", 3),
        morph_iterations=cfg.get("morph_iterations", 1),
        use_clahe=bool(cfg.get("use_clahe", 1)),
        clahe_clip=cfg.get("clahe_clip", 2.0),
        dark_digits=bool(cfg.get("dark_digits", True)),
        shear_factor=cfg.get("shear_factor", args.shear)
    )
    
    det_cfg = DetectionConfig(
        segment_threshold=cfg.get("segment_threshold", args.threshold),
        min_display_area=cfg.get("min_display_area", 0.01),
        max_display_area=cfg.get("max_display_area", 0.90),
        min_aspect_ratio=cfg.get("min_aspect_ratio", 1.5),
        max_aspect_ratio=cfg.get("max_aspect_ratio", 10.0),
        use_manual_roi=bool(cfg.get("use_manual_roi", True)),
        manual_roi_x_pct=cfg.get("manual_roi_x", 23) / 100.0,
        manual_roi_y_pct=cfg.get("manual_roi_y", 58) / 100.0,
        manual_roi_w_pct=cfg.get("manual_roi_w", 25) / 100.0,
        manual_roi_h_pct=cfg.get("manual_roi_h", 18) / 100.0,
        digit_min_width=cfg.get("digit_min_width", 5),
        digit_min_height=cfg.get("digit_min_height", 8),
    )

    detector = SevenSegmentDetector(
        pre_cfg=pre_cfg,
        det_cfg=det_cfg,
        debug=args.debug
    )

    if args.image:
        run_image(detector, args.image)
    else:
        run_webcam(detector, camera_index=args.camera)