"""
=============================================================================
HERRAMIENTA DE CALIBRACIÓN MANUAL DE SEGMENTOS
=============================================================================
Permite ajustar visualmente los umbrales y posiciones de segmentos para
optimizar la precisión en una báscula o display específico.

Uso:
    python calibration_tool.py --image captura.png
    python calibration_tool.py --camera 0
=============================================================================
"""

import cv2
import numpy as np
import json
import time
from typing import Dict, Tuple

# Importar el detector principal
from seven_segment_detector import (
    SevenSegmentDetector, PreprocessConfig, DetectionConfig,
    SEGMENT_POSITIONS, SEGMENT_MAP, SAMPLING_POSITIONS
)

# ─────────────────────────────────────────────
# NOMBRES DE LOS SEGMENTOS
# ─────────────────────────────────────────────
SEGMENT_NAMES = ['a (sup)', 'b (der-arr)', 'c (der-ab)', 
                 'd (inf)', 'e (izq-ab)', 'f (izq-arr)', 'g (centro)']


class CalibrationTool:
    """
    Herramienta interactiva para calibrar el detector de 7 segmentos.
    
    Funcionalidades:
    - Ajuste visual del umbral de segmentos con trackbars
    - Visualización de regiones de segmentos sobre el dígito
    - Prueba en tiempo real de los cambios
    - Exportación de configuración calibrada a JSON
    """

    WINDOW_MAIN = "Calibracion 7-Segmentos"
    WINDOW_DIGIT = "Detalle Digito"
    WINDOW_CTRL  = "Panel de Control"

    def __init__(self, config_path: str = "calibration.json"):
        self.config_path = config_path
        self.config = self._load_config()

        # Crear detector con config cargada
        pre_cfg = PreprocessConfig(
            blur_kernel=self.config["blur_kernel"],
            use_adaptive=self.config["use_adaptive"],
            adaptive_block=self.config["adaptive_block"],
            adaptive_c=self.config["adaptive_c"],
            morph_kernel=self.config["morph_kernel"],
            clahe_clip=self.config["clahe_clip"],
        )
        det_cfg = DetectionConfig(
            segment_threshold=self.config["segment_threshold"],
            min_display_area=self.config["min_display_area"],
            max_display_area=self.config["max_display_area"],
            min_aspect_ratio=self.config["min_aspect_ratio"],
            max_aspect_ratio=self.config["max_aspect_ratio"],
        )
        self.detector = SevenSegmentDetector(pre_cfg=pre_cfg, det_cfg=det_cfg)

        self.current_frame = None
        self.selected_digit = 0  # Índice del dígito seleccionado para zoom

    def _load_config(self) -> Dict:
        """Carga configuración desde archivo o usa defaults."""
        defaults = {
            "blur_kernel": 5,
            "use_adaptive": True,
            "adaptive_block": 11,
            "adaptive_c": 2,
            "morph_kernel": 3,
            "clahe_clip": 20,          # x10 para trackbar int
            "segment_threshold": 15,   # x100 para trackbar int
            "min_display_area": 1,     # x100
            "max_display_area": 90,    # x100
            "min_aspect_ratio": 15,    # x10
            "max_aspect_ratio": 100,   # x10
            "dark_digits": 1,          # 1 para LCD, 0 para LED
            "shear_factor": 50,        # +50 para trackbar int (rango 0-100 mapeado a -0.5 a 0.5)
            "use_manual_roi": 0,
            "manual_roi_x": 10,
            "manual_roi_y": 10,
            "manual_roi_w": 80,
            "manual_roi_h": 80,
        }
        try:
            with open(self.config_path, 'r') as f:
                loaded = json.load(f)
                # Escalar los valores float de vuelta a enteros de trackbar
                if "clahe_clip" in loaded:
                    loaded["clahe_clip"] = int(loaded["clahe_clip"] * 10.0)
                if "segment_threshold" in loaded:
                    loaded["segment_threshold"] = int(loaded["segment_threshold"] * 100.0)
                if "min_display_area" in loaded:
                    loaded["min_display_area"] = int(loaded["min_display_area"] * 100.0)
                if "max_display_area" in loaded:
                    loaded["max_display_area"] = int(loaded["max_display_area"] * 100.0)
                if "min_aspect_ratio" in loaded:
                    loaded["min_aspect_ratio"] = int(loaded["min_aspect_ratio"] * 10.0)
                if "max_aspect_ratio" in loaded:
                    loaded["max_aspect_ratio"] = int(loaded["max_aspect_ratio"] * 10.0)
                if "shear_factor" in loaded:
                    loaded["shear_factor"] = int(loaded["shear_factor"] * 100.0) + 50
                # Convertir booleanos a enteros para los trackbars
                for k, v in list(loaded.items()):
                    if isinstance(v, bool):
                        loaded[k] = 1 if v else 0
                defaults.update(loaded)
                print(f"[INFO] Configuración cargada desde {self.config_path}")
        except FileNotFoundError:
            print(f"[INFO] Usando configuración por defecto")
        return defaults

    def save_config(self):
        """Exporta la configuración actual a JSON."""
        export = {
            "blur_kernel": self.config["blur_kernel"],
            "use_adaptive": bool(self.config["use_adaptive"]),
            "adaptive_block": self.config["adaptive_block"],
            "adaptive_c": self.config["adaptive_c"],
            "morph_kernel": self.config["morph_kernel"],
            "clahe_clip": self.config["clahe_clip"] / 10.0,
            "segment_threshold": self.config["segment_threshold"] / 100.0,
            "min_display_area": self.config["min_display_area"] / 100.0,
            "max_display_area": self.config["max_display_area"] / 100.0,
            "min_aspect_ratio": self.config["min_aspect_ratio"] / 10.0,
            "max_aspect_ratio": self.config["max_aspect_ratio"] / 10.0,
            "dark_digits": self.config.get("dark_digits", 1),
            "shear_factor": (self.config.get("shear_factor", 50) - 50) / 100.0,
            "use_manual_roi": self.config.get("use_manual_roi", 0),
            "manual_roi_x": self.config.get("manual_roi_x", 10),
            "manual_roi_y": self.config.get("manual_roi_y", 10),
            "manual_roi_w": self.config.get("manual_roi_w", 80),
            "manual_roi_h": self.config.get("manual_roi_h", 80),
        }
        with open(self.config_path, 'w') as f:
            json.dump(export, f, indent=2)
        print(f"[GUARDADO] Configuración exportada a {self.config_path}")

    def _apply_config(self):
        """Aplica la configuración actual al detector."""
        p = self.detector.pre
        d = self.detector.det

        p.blur_kernel = max(1, self.config["blur_kernel"] | 1)  # Forzar impar
        p.use_adaptive = bool(self.config["use_adaptive"])
        p.adaptive_block = max(3, self.config["adaptive_block"] | 1)
        p.adaptive_c = self.config["adaptive_c"]
        p.morph_kernel = max(1, self.config["morph_kernel"])
        p.clahe_clip = self.config["clahe_clip"] / 10.0
        p.dark_digits = bool(self.config.get("dark_digits", 1))
        p.shear_factor = (self.config.get("shear_factor", 50) - 50) / 100.0

        d.segment_threshold = self.config["segment_threshold"] / 100.0
        d.min_display_area = self.config["min_display_area"] / 100.0
        d.max_display_area = self.config["max_display_area"] / 100.0
        d.min_aspect_ratio = self.config["min_aspect_ratio"] / 10.0
        d.max_aspect_ratio = self.config["max_aspect_ratio"] / 10.0
        
        d.use_manual_roi = bool(self.config.get("use_manual_roi", 0))
        d.manual_roi_x_pct = self.config.get("manual_roi_x", 10) / 100.0
        d.manual_roi_y_pct = self.config.get("manual_roi_y", 10) / 100.0
        d.manual_roi_w_pct = self.config.get("manual_roi_w", 80) / 100.0
        d.manual_roi_h_pct = self.config.get("manual_roi_h", 80) / 100.0

    def _create_trackbars(self):
        """Crea el panel de control con trackbars."""
        cv2.namedWindow(self.WINDOW_CTRL, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_CTRL, 500, 600)

        params = [
            ("Umbral Segmento %", "segment_threshold", 0, 50),
            ("Auto (0) / Manual ROI (1)", "use_manual_roi", 0, 1),
            ("Manual X %", "manual_roi_x", 0, 100),
            ("Manual Y %", "manual_roi_y", 0, 100),
            ("Manual Ancho %", "manual_roi_w", 1, 100),
            ("Manual Alto %", "manual_roi_h", 1, 100),
            ("Blur Kernel (impar)", "blur_kernel", 1, 15),
            ("CLAHE Clip x10", "clahe_clip", 1, 40),
            ("Morph Kernel", "morph_kernel", 1, 9),
            ("Adapt. Block", "adaptive_block", 3, 51),
            ("Adapt. C", "adaptive_c", 0, 20),
            ("Use Adaptive", "use_adaptive", 0, 1),
            ("LCD (1) / LED (0)", "dark_digits", 0, 1),
            ("Inclinacion (deskew)", "shear_factor", 0, 100),
            ("Min Area %", "min_display_area", 0, 50),
            ("Max Area %", "max_display_area", 50, 100),
            ("Min Aspecto x10", "min_aspect_ratio", 5, 50),
            ("Max Aspecto x10", "max_aspect_ratio", 20, 200),
        ]

        for label, key, min_val, max_val in params:
            cv2.createTrackbar(
                label, self.WINDOW_CTRL,
                int(self.config.get(key, min_val)),
                max_val,
                lambda val, k=key: self._on_trackbar(k, val)
            )

    def _on_trackbar(self, key: str, value: int):
        """Callback cuando se mueve un trackbar."""
        self.config[key] = value
        self._apply_config()

    def _draw_segment_regions(
        self, digit_img: np.ndarray, segments: Tuple[int, ...]
    ) -> np.ndarray:
        """
        Dibuja las regiones de los 7 segmentos sobre la imagen del dígito.
        Verde = ON, Rojo = OFF
        """
        vis = cv2.resize(digit_img.copy(), (120, 200))
        h, w = vis.shape[:2]

        for i, ((x1p, y1p, x2p, y2p), is_on) in enumerate(
            zip(SAMPLING_POSITIONS, segments)
        ):
            x1 = int(x1p * w)
            y1 = int(y1p * h)
            x2 = int(x2p * w)
            y2 = int(y2p * h)

            color = (0, 200, 0) if is_on else (0, 0, 200)
            alpha = 0.4 if is_on else 0.2

            overlay = vis.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)

            # Etiqueta del segmento
            mid_x = (x1 + x2) // 2
            mid_y = (y1 + y2) // 2
            cv2.putText(vis, ['a','b','c','d','e','f','g'][i],
                        (mid_x - 4, mid_y + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return vis

    def _build_info_panel(self, result: Dict) -> np.ndarray:
        """Construye un panel informativo con los resultados actuales."""
        panel = np.zeros((300, 400, 3), dtype=np.uint8)
        y = 25

        def put(text, color=(200, 200, 200), scale=0.55):
            nonlocal y
            cv2.putText(panel, text, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
            y += int(scale * 35)

        put("=== ESTADO DEL DETECTOR ===", (100, 220, 255), 0.6)
        put(f"Display: {'SI' if result['display_found'] else 'NO'}",
            (0, 200, 0) if result['display_found'] else (0, 0, 220))
        put(f"Numero:  {result['number'] or '---'}", (0, 220, 100), 0.7)
        put(f"Confianza: {result['confidence']:.1%}",
            (0, 200, 0) if result['confidence'] > 0.7 else (0, 180, 220))
        put(f"FPS: {result['fps']:.1f}")
        put("")
        put("=== DIGITOS ===", (100, 220, 255), 0.6)

        for i, d in enumerate(result['digits']):
            seg_str = ''.join(map(str, d['segments']))
            put(f"  D{i+1}: {d['digit'] or '?'} | {seg_str} | {d['confidence']:.0%}",
                (0, 200, 0) if d['digit'] is not None else (0, 100, 200))

        put("")
        put("=== CONTROLES ===", (200, 200, 100), 0.5)
        put("  s: Guardar config", scale=0.45)
        put("  +/-: Seleccionar digito", scale=0.45)
        put("  q/ESC: Salir", scale=0.45)

        return panel

    def run(self, source):
        """
        Ejecuta la herramienta de calibración.
        
        Args:
            source: índice de cámara (int) o ruta de imagen (str)
        """
        cv2.namedWindow(self.WINDOW_MAIN, cv2.WINDOW_NORMAL)
        cv2.namedWindow(self.WINDOW_DIGIT, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_DIGIT, 500, 250)
        self._create_trackbars()

        # Configurar fuente de video
        if isinstance(source, str):
            # Imagen estática: repetir el mismo frame
            frame_static = cv2.imread(source)
            if frame_static is None:
                print(f"[ERROR] No se pudo cargar: {source}")
                return
            cap = None
        else:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print(f"[ERROR] No se pudo abrir cámara {source}")
                return
            frame_static = None

        print("\n[CALIBRACIÓN INICIADA]")
        print("  Ajusta los sliders para optimizar la detección")
        print("  's' para guardar configuración")
        print("  'q' para salir\n")

        while True:
            # Obtener frame
            if cap is not None:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue
            else:
                frame = frame_static.copy()
                time.sleep(0.05)  # Evitar CPU al 100% con imagen estática

            # Procesar
            result = self.detector.process_frame(frame)

            # Ventana principal con anotaciones
            vis_frame = frame.copy()

            if result["display_found"]:
                x, y, w, h = result["display_rect"]
                cv2.rectangle(vis_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                if result["number"]:
                    cv2.putText(vis_frame, result["number"],
                                (x, max(30, y - 10)),
                                cv2.FONT_HERSHEY_DUPLEX, 1.2,
                                (0, 255, 80), 2, cv2.LINE_AA)

            # Panel de detalle de dígitos
            digit_panels = []
            for i, d in enumerate(result['digits']):
                if d['bbox'] is not None and result['display_found']:
                    # Usar la imagen del dígito extraída por el detector
                    digit_crop = d.get('image')
                    if digit_crop is not None and digit_crop.size > 0:
                        seg_vis = self._draw_segment_regions(
                            digit_crop, d['segments']
                        )
                        # Añadir etiqueta
                        label = f"D{i+1}:{d['digit'] or '?'}"
                        cv2.putText(seg_vis, label, (2, 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (200, 255, 200), 1)
                        digit_panels.append(seg_vis)

            # Construir panel de dígitos
            if digit_panels:
                # Unificar altura
                max_h = max(p.shape[0] for p in digit_panels)
                padded = []
                for p in digit_panels:
                    if p.shape[0] < max_h:
                        pad = np.zeros((max_h - p.shape[0], p.shape[1], 3),
                                       dtype=np.uint8)
                        p = np.vstack([p, pad])
                    padded.append(p)
                combined_digits = np.hstack(padded)
            else:
                combined_digits = np.zeros((200, 400, 3), dtype=np.uint8)
                cv2.putText(combined_digits, "Sin digitos detectados",
                            (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (100, 100, 100), 1)

            # Panel info
            info_panel = self._build_info_panel(result)
            # Ajustar alturas para combinar
            h1 = combined_digits.shape[0]
            h2 = info_panel.shape[0]
            if h1 > h2:
                info_panel = np.vstack([
                    info_panel,
                    np.zeros((h1 - h2, info_panel.shape[1], 3), dtype=np.uint8)
                ])
            elif h2 > h1:
                combined_digits = np.vstack([
                    combined_digits,
                    np.zeros((h2 - h1, combined_digits.shape[1], 3), dtype=np.uint8)
                ])

            # Ajustar anchuras
            target_w = 400
            if combined_digits.shape[1] != target_w:
                combined_digits = cv2.resize(
                    combined_digits,
                    (target_w, combined_digits.shape[0])
                )
            if info_panel.shape[1] != target_w:
                info_panel = cv2.resize(
                    info_panel,
                    (target_w, info_panel.shape[0])
                )

            bottom_panel = np.hstack([combined_digits, info_panel])
            cv2.imshow(self.WINDOW_DIGIT, bottom_panel)
            
            # Combinar frame original con imagen binaria para que el usuario "entienda" lo que ve el algoritmo
            binary_img = result.get("binary")
            if binary_img is not None:
                binary_bgr = cv2.cvtColor(binary_img, cv2.COLOR_GRAY2BGR)
                
                # Para evitar una ventana extremadamente ancha, escalar si es muy grande
                if vis_frame.shape[1] > 800:
                    scale = 800 / vis_frame.shape[1]
                    vis_frame = cv2.resize(vis_frame, (0, 0), fx=scale, fy=scale)
                    binary_bgr = cv2.resize(binary_bgr, (0, 0), fx=scale, fy=scale)
                    
                combined_main = np.hstack([vis_frame, binary_bgr])
                
                # Títulos en la imagen combinada
                cv2.putText(combined_main, "ORIGINAL", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(combined_main, "BINARIO (Lo que ve la maquina)", (vis_frame.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.imshow(self.WINDOW_MAIN, combined_main)
            else:
                cv2.imshow(self.WINDOW_MAIN, vis_frame)

            # Teclas
            key = cv2.waitKey(1 if cap else 50) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('s'):
                self.save_config()

        if cap:
            cap.release()
        cv2.destroyAllWindows()
        print("\n[CALIBRACIÓN TERMINADA]")
        print(f"Configuración actual:")
        print(f"  segment_threshold = {self.detector.det.segment_threshold:.2f}")
        print(f"  use_adaptive      = {self.detector.pre.use_adaptive}")
        print(f"  clahe_clip        = {self.detector.pre.clahe_clip:.1f}")


# ─────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Herramienta de calibración para detector 7-segmentos"
    )
    parser.add_argument("--image", type=str, default=None,
                        help="Imagen de prueba para calibrar")
    parser.add_argument("--camera", type=int, default=0,
                        help="Índice de la cámara")
    parser.add_argument("--config", type=str, default="calibration.json",
                        help="Archivo de configuración")
    args = parser.parse_args()

    tool = CalibrationTool(config_path=args.config)
    source = args.image if args.image else args.camera
    tool.run(source)
