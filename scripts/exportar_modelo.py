"""Exporta el modelo a ONNX u OpenVINO y comprueba que detecta lo mismo, más rápido, en CPU.

    python scripts/exportar_modelo.py --formato onnx --comparar
    python scripts/exportar_modelo.py --formato todos --comparar      # onnx y openvino

Deja models/best.onnx y/o models/best_openvino_model/ junto al .pt. Para usarlo en la app y la web,
poner `formato_inferencia: onnx` (u openvino) en config.yaml. Si después se reinstala models/best.pt,
hay que volver a exportar: mientras tanto se usa el .pt (ver src/vision/modelos.py).

--comparar mide, sobre fotos de valid (cuadradas) y fotos reales de images/test (verticales y
apaisadas): milisegundos por foto, cuántas fotos dan el mismo número de cajas que PyTorch y qué
fracción de cajas coincide (IoU >= 0,9). Un exportado correcto da ~100 %. Las fotos no cuadradas
importan: con un exportado de tamaño fijo, solo esas difieren.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.utils.config import cargar_config  # noqa: E402
from src.vision import modelos  # noqa: E402
from src.vision.detector import CONF_FOTO_DEFAULT, IOU_FOTO_DEFAULT  # noqa: E402


def iou_matriz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda c: (c[:, 2:] - c[:, :2]).prod(1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def inferir(modelo, fotos, imgsz):
    """(ms por foto, [cajas xyxy por foto]) tras 3 pasadas de calentamiento."""
    for f in fotos[:3]:
        modelo.predict(f, imgsz=imgsz, conf=CONF_FOTO_DEFAULT, iou=IOU_FOTO_DEFAULT, agnostic_nms=True, verbose=False)
    cajas, inicio = [], time.perf_counter()
    for f in fotos:
        r = modelo.predict(f, imgsz=imgsz, conf=CONF_FOTO_DEFAULT, iou=IOU_FOTO_DEFAULT, agnostic_nms=True,
                           verbose=False)[0]
        cajas.append(r.boxes.xyxy.cpu().numpy())
    return 1000 * (time.perf_counter() - inicio) / len(fotos), cajas


def coincidencia(ref, otro):
    """(fotos con el mismo conteo, fracción de cajas de referencia con pareja IoU >= 0,9)."""
    iguales, pares, total = 0, 0, 0
    for a, b in zip(ref, otro):
        iguales += len(a) == len(b)
        total += len(a)
        if len(a) and len(b):
            pares += int((iou_matriz(a, b).max(1) >= 0.9).sum())
    return iguales, (pares / total if total else 1.0)


def main() -> None:
    p = argparse.ArgumentParser(description="Exportar el modelo a ONNX / OpenVINO")
    p.add_argument("--modelo", type=Path, default=RAIZ / "models" / "best.pt")
    p.add_argument("--formato", choices=["onnx", "openvino", "todos"], default="onnx")
    p.add_argument("--comparar", action="store_true", help="Medir velocidad y coincidencia contra PyTorch")
    p.add_argument("--fotos", type=int, default=40, help="Fotos por grupo (valid y reales) para comparar")
    args = p.parse_args()

    imgsz = cargar_config().imgsz
    formatos = ["onnx", "openvino"] if args.formato == "todos" else [args.formato]
    for formato in formatos:
        destino = modelos.exportar(args.modelo, formato, imgsz)
        print(f"Exportado {formato}: {destino.relative_to(RAIZ)} (imgsz={imgsz})")
    if not args.comparar:
        return

    rutas = (sorted((RAIZ / "images" / "valid" / "images").glob("*.jpg"))[:args.fotos]
             + sorted((RAIZ / "images" / "test" / "images").glob("[ep]*.jpg"))[:args.fotos])
    fotos = [cv2.imdecode(np.fromfile(str(r), np.uint8), cv2.IMREAD_COLOR) for r in rutas]
    ms_pt, ref = inferir(modelos._yolo(str(args.modelo)), fotos, imgsz)
    print(f"\n{len(fotos)} fotos (valid + reales no cuadradas), imgsz={imgsz}, conf={CONF_FOTO_DEFAULT}")
    print(f"{'formato':10}{'ms/foto':>9}{'velocidad':>11}{'mismo conteo':>15}{'cajas iguales':>15}")
    print(f"{'pt':10}{ms_pt:9.1f}{'1,00x':>11}{'(referencia)':>15}{'':>15}")
    for formato in formatos:
        ms, cajas = inferir(modelos._yolo(str(modelos.ruta_exportada(args.modelo, formato))), fotos, imgsz)
        iguales, frac = coincidencia(ref, cajas)
        print(f"{formato:10}{ms:9.1f}{ms_pt / ms:10.2f}x{f'{iguales}/{len(fotos)}':>15}{100 * frac:14.1f}%")


if __name__ == "__main__":
    main()
