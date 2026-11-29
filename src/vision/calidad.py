"""Chequeo de calidad de una foto antes de analizarla: ¿está enfocada y con luz suficiente?

- Nitidez: energía de la segunda derivada (detalle fino) en horizontal y en vertical, y se toma
  la MENOR de las dos: una foto movida conserva bordes en un sentido pero los pierde en el otro
  (el Laplaciano clásico mezcla ambos y no la detecta). Se mide por zonas y se toma una de las
  más nítidas (percentil 90): un fondo desenfocado a propósito pasa si la fruta está nítida.
- Brillo: promedio de gris (0-255) y percentil 95. Oscura = ambos bajos (no hay ni una zona clara).

Se trabaja sobre la foto reducida a LADO_ANALISIS px para que los umbrales no dependan de la
resolución de la cámara. Umbrales elegidos con fotos reales y versiones degradadas:
    python scripts/calibrar_calidad.py
"""
import cv2
import numpy as np

LADO_ANALISIS = 1024
ZONAS = 4                  # grilla de 4x4 zonas
NITIDEZ_MIN = 2.5          # 284 fotos reales: 1 rechazada (stock chica y blanda); degradadas: 100 % detectadas
BRILLO_MIN = 45.0          # gris promedio
BRILLO_P95_MIN = 90.0      # y ni siquiera las partes claras llegan a esto
_D2 = np.array([[1.0, -2.0, 1.0]])   # segunda derivada horizontal (su traspuesta: vertical)


def medir(imagen: np.ndarray) -> dict:
    """{"nitidez", "brillo", "brillo_p95"} de una imagen BGR."""
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY) if imagen.ndim == 3 else imagen
    escala = LADO_ANALISIS / max(gris.shape[:2])
    if escala < 1:
        gris = cv2.resize(gris, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    g = gris.astype(np.float64)
    energia_x = cv2.filter2D(g, -1, _D2) ** 2
    energia_y = cv2.filter2D(g, -1, _D2.T) ** 2
    alto, ancho = gris.shape[:2]
    zonas = []
    for i in range(ZONAS):
        for j in range(ZONAS):
            z = (slice(alto * i // ZONAS, alto * (i + 1) // ZONAS), slice(ancho * j // ZONAS, ancho * (j + 1) // ZONAS))
            zonas.append(min(energia_x[z].mean(), energia_y[z].mean()))
    return {"nitidez": float(np.percentile(zonas, 90)), "brillo": float(gris.mean()),
            "brillo_p95": float(np.percentile(gris, 95))}


def problema(imagen: np.ndarray):
    """Mensaje para el operador si hay que repetir la foto, o None si está bien."""
    m = medir(imagen)
    if m["brillo"] < BRILLO_MIN and m["brillo_p95"] < BRILLO_P95_MIN:
        return (f"salió muy oscura (brillo {m['brillo']:.0f} de 255; mínimo {BRILLO_MIN:.0f}). "
                "Repite la foto con más luz o enciende la luz del soporte.")
    if m["nitidez"] < NITIDEZ_MIN:
        return (f"salió borrosa o movida (nitidez {m['nitidez']:.1f}; mínimo {NITIDEZ_MIN:.1f}). "
                "Repite la foto con la cámara quieta y enfocada en la fruta.")
    return None


def problema_archivo(ruta):
    """Como `problema`, leyendo el archivo. Si no se puede decodificar devuelve None: el análisis
    lo informará como archivo dañado (este chequeo no reemplaza esa validación)."""
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    imagen = cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos.size else None
    return None if imagen is None else problema(imagen)
