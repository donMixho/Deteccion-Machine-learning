"""Calibra los umbrales de src/vision/calidad.py con fotos reales y versiones degradadas.

    python scripts/calibrar_calidad.py

Fotos buenas: las 58 fotos reales de images/test (Pexels) y las de valid del dataset (incluye
frames de la cinta, que ya traen algo de desenfoque por movimiento y deben pasar).
Fotos malas (sintéticas, a partir de las buenas): desenfoque gaussiano fuerte, movimiento y poca luz.
Un buen umbral no rechaza ninguna buena y rechaza casi todas las malas.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.vision import calidad  # noqa: E402

EXT = {".jpg", ".jpeg", ".png"}


def leer(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def reducir(img):
    k = calidad.LADO_ANALISIS / max(img.shape[:2])
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img


def degradadas(img):
    img = reducir(img)
    nucleo = np.zeros((25, 25), np.float32)
    nucleo[12, :] = 1 / 25
    return {"desenfoque": cv2.GaussianBlur(img, (0, 0), 6), "movida": cv2.filter2D(img, -1, nucleo),
            "oscura": (img.astype(np.float32) * 0.15).astype(np.uint8)}


def main():
    buenas = [p for p in sorted((RAIZ / "images" / "test" / "images").iterdir()) if p.suffix.lower() in EXT]
    buenas += sorted((RAIZ / "images" / "valid" / "images").glob("*.jpg"))
    medidas_buenas, medidas_malas = [], {"desenfoque": [], "movida": [], "oscura": []}
    for p in buenas:
        img = leer(p)
        medidas_buenas.append((p.name, calidad.medir(img), calidad.problema(img)))
        for tipo, mala in degradadas(img).items():
            medidas_malas[tipo].append(calidad.problema(mala))
    nit = np.array([m["nitidez"] for _, m, _ in medidas_buenas])
    bri = np.array([m["brillo"] for _, m, _ in medidas_buenas])
    print(f"{len(buenas)} fotos buenas | nitidez p1={np.percentile(nit, 1):.0f} min={nit.min():.0f}"
          f" | brillo p1={np.percentile(bri, 1):.0f} min={bri.min():.0f}")
    rechazadas = [(n, round(m["nitidez"]), round(m["brillo"])) for n, m, pr in medidas_buenas if pr]
    print(f"Buenas rechazadas (debería ser 0): {len(rechazadas)} {rechazadas[:5]}")
    for tipo, res in medidas_malas.items():
        print(f"Malas '{tipo}' detectadas: {sum(r is not None for r in res)}/{len(res)}")


if __name__ == "__main__":
    main()
