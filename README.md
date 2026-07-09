# 🔢 Sistema de Reconocimiento de 7 Segmentos

Sistema profesional para detectar y reconocer números en **displays de 7 segmentos** (básculas digitales, medidores, relojes) usando OpenCV y análisis de segmentos.

---

## 📁 Estructura del proyecto

```
seven_segment_ocr/
├── seven_segment_detector.py   ← Detector principal (webcam + imágenes)
├── calibration_tool.py         ← Herramienta de calibración interactiva
├── test_and_generate.py        ← Tests y generador de imágenes sintéticas
├── requirements.txt            ← Dependencias
└── README.md                   ← Este archivo
```

---

## ⚙️ Instalación

### 1. Clonar / descargar el proyecto
```bash
cd tu_carpeta
```

### 2. Instalar dependencias
```bash
pip install -r requirements.txt
```

O manualmente:
```bash
pip install opencv-python numpy
```

**Python requerido:** 3.8 o superior

---

## 🚀 Cómo ejecutar

### Modo webcam (tiempo real)
```bash
python seven_segment_detector.py
```

### Con cámara específica
```bash
python seven_segment_detector.py --camera 1
```

### Imagen estática
```bash
python seven_segment_detector.py --image foto_bascula.png
```

### Generar imagen de prueba
```bash
python test_and_generate.py --number 1234
python seven_segment_detector.py --image demo_1234.png
```

### Ejecutar todos los tests
```bash
python test_and_generate.py --test
```

### Herramienta de calibración
```bash
python calibration_tool.py --camera 0
python calibration_tool.py --image foto_bascula.png
```

---

## 🎮 Controles (modo webcam)

| Tecla | Acción |
|-------|--------|
| `q` / `ESC` | Salir |
| `s` | Guardar captura de pantalla |
| `b` | Mostrar/ocultar imagen binaria |
| `+` | Aumentar sensibilidad de segmentos |
| `-` | Reducir sensibilidad de segmentos |

---

## 🔧 Cómo funciona el sistema

### Pipeline de procesamiento

```
Frame de cámara
     │
     ▼
1. PREPROCESAMIENTO
   ├── Conversión a escala de grises
   ├── CLAHE (mejora de contraste adaptativo)
   ├── Gaussian Blur (reducción de ruido)
   ├── Umbralización adaptativa/Otsu (binarización)
   └── Morfología (cierre y apertura)
     │
     ▼
2. DETECCIÓN DEL DISPLAY
   ├── findContours() para contornos externos
   ├── Filtro por área (% del frame)
   └── Filtro por relación de aspecto (ancho > alto)
     │
     ▼
3. CORRECCIÓN DE PERSPECTIVA
   ├── getPerspectiveTransform() si hay 4 puntos
   └── Recorte simple como fallback
     │
     ▼
4. EXTRACCIÓN DE DÍGITOS
   ├── Nuevo umbral sobre el display recortado
   ├── findContours() para cada dígito
   └── Filtro dimensional + ordenado izq→der
     │
     ▼
5. ANÁLISIS DE 7 SEGMENTOS
   ├── División del dígito en 7 regiones
   ├── Cálculo de densidad de píxeles por región
   └── Umbral → ON (1) / OFF (0)
     │
     ▼
6. MAPEO A DÍGITO
   ├── Búsqueda exacta en SEGMENT_MAP
   ├── Fallback: distancia de Hamming mínima
   └── Confianza según distancia
     │
     ▼
7. ESTABILIZACIÓN TEMPORAL
   ├── Historial de últimas N lecturas
   └── Confirmar si K frames consecutivos coinciden
```

### Distribución de los 7 segmentos

```
    ─── a ───
   |         |
   f         b
   |         |
    ─── g ───
   |         |
   e         c
   |         |
    ─── d ───
```

### Tabla de segmentos por dígito

| Dígito | a | b | c | d | e | f | g |
|--------|---|---|---|---|---|---|---|
| 0      | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | - |
| 1      | - | ✓ | ✓ | - | - | - | - |
| 2      | ✓ | ✓ | - | ✓ | ✓ | - | ✓ |
| 3      | ✓ | ✓ | ✓ | ✓ | - | - | ✓ |
| 4      | - | ✓ | ✓ | - | - | ✓ | ✓ |
| 5      | ✓ | - | ✓ | ✓ | - | ✓ | ✓ |
| 6      | ✓ | - | ✓ | ✓ | ✓ | ✓ | ✓ |
| 7      | ✓ | ✓ | ✓ | - | - | - | - |
| 8      | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 9      | ✓ | ✓ | ✓ | ✓ | - | ✓ | ✓ |

---

## 🔩 Parámetros de configuración

### PreprocessConfig
| Parámetro | Defecto | Descripción |
|-----------|---------|-------------|
| `blur_kernel` | 5 | Tamaño del kernel Gaussian Blur (impar) |
| `use_adaptive` | True | Umbral adaptativo vs Otsu |
| `adaptive_block` | 11 | Bloque para umbral adaptativo |
| `adaptive_c` | 2 | Constante sustraída en umbral adaptativo |
| `morph_kernel` | 3 | Kernel para operaciones morfológicas |
| `clahe_clip` | 2.0 | Clip limit de CLAHE |

### DetectionConfig
| Parámetro | Defecto | Descripción |
|-----------|---------|-------------|
| `segment_threshold` | 0.15 | % de píxeles activos para segmento ON |
| `min_display_area` | 0.01 | Área mínima del display (% del frame) |
| `max_display_area` | 0.90 | Área máxima del display (% del frame) |
| `min_aspect_ratio` | 1.5 | Ratio ancho/alto mínimo del display |
| `max_aspect_ratio` | 10.0 | Ratio ancho/alto máximo del display |

---

## 🎯 Calibración para una báscula real

### Pasos recomendados

1. **Capturar imagen de referencia:**
   ```bash
   python seven_segment_detector.py --camera 0
   # Presiona 's' para guardar una captura
   ```

2. **Abrir herramienta de calibración:**
   ```bash
   python calibration_tool.py --image captura_XXXXX.png
   ```

3. **Ajustar parámetros:**
   - Mueve el slider `Umbral Segmento %` hasta que los segmentos se detecten correctamente
   - Si hay mucho ruido → aumenta `Blur Kernel`
   - Si la imagen es muy oscura → aumenta `CLAHE Clip`
   - Si detecta el display incorrectamente → ajusta `Min/Max Aspecto`

4. **Guardar y usar:**
   ```bash
   # Presiona 's' en la herramienta de calibración
   # Se guarda en calibration.json
   ```

### Problemas comunes y soluciones

| Problema | Causa probable | Solución |
|----------|---------------|----------|
| No detecta display | Área/aspecto fuera de rango | Ajustar `min/max_display_area` y `aspect_ratio` |
| Dígitos incorrectos | Umbral de segmento mal | Ajustar `segment_threshold` en calibración |
| Lectura inestable | Ruido de cámara | Aumentar `stable_frames` o `history_size` |
| Mala binarización | Iluminación variable | Activar `use_adaptive=True`, subir `clahe_clip` |
| Detecta ruido como dígito | Umbral bajo | Aumentar `digit_min_width/height` |

---

## 🚀 Mejoras futuras

### Corto plazo
- [ ] Detección de punto decimal y signo negativo
- [ ] Soporte para displays con separadores (ej. "12.34 kg")
- [ ] Configuración por perfil de báscula guardada en JSON
- [ ] Exportar lecturas a CSV con timestamp

### Mediano plazo
- [ ] **Red neuronal liviana (CNN)** para clasificación de dígitos más robusta
- [ ] Template matching como alternativa al análisis de segmentos
- [ ] Soporte para displays LCD de diferentes colores

### Largo plazo
- [ ] Modelo TFLite para ejecución en Raspberry Pi / dispositivos embebidos
- [ ] API REST para integraciones externas
- [ ] Dataset público para entrenar CNN propia

---

## 📦 Dependencias

| Librería | Versión | Uso |
|----------|---------|-----|
| `opencv-python` | ≥ 4.8.0 | Procesamiento de imagen y video |
| `numpy` | ≥ 1.24.0 | Operaciones matriciales |

---

## 📝 Licencia

MIT License — libre para uso personal y comercial.
