"""Audita las etiquetas de train/valid contra un modelo y propone correcciones.

    python scripts/auditar_etiquetas.py                       # usa models/best.pt
    python scripts/auditar_etiquetas.py --modelo runs/.../best.pt --hoja reports/auditoria

Escribe en data/01_raw/correcciones_etiquetas/ (las aplica preparar_dataset_2clases.py):
  - agregadas.csv: manzanas que el modelo ve con confianza alta y no tienen etiqueta.
    En las fotos de montones/canastos del dataset as_ muchas manzanas quedaron sin etiquetar;
    eso le enseña al modelo que una manzana en un montón es fondo.
  - excluidas.csv: fotos cuyas cajas están corridas (varias etiquetas sin ninguna detección
    cerca). Una caja corrida enseña a dibujar cajas entre dos manzanas.
Las fotos listadas en rechazadas_revision.csv (revisión visual: queques, perros, peras...) no
reciben etiquetas agregadas.

Test no se toca: es la referencia para comparar modelos. Revisar la hoja (--hoja) antes de entrenar:
es una propuesta automática y un error aquí se aprende.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from preparar_dataset_2clases import EXTENSIONES, ORIGEN, etiqueta_2clases  # noqa: E402

CARPETA = RAIZ / "data" / "01_raw" / "correcciones_etiquetas"
CONF_AGREGAR = 0.60      # solo detecciones muy seguras se vuelven etiqueta
IOU_EXISTE = 0.30        # una detección que solapa así con una etiqueta ya está etiquetada
IOMIN_EXISTE = 0.50      # ... o si queda mayormente dentro de una etiqueta (o la contiene)
CONF_BUSCAR = 0.10       # para decidir que una etiqueta "no tiene detección" se mira hasta aquí
MIN_SIN_DETECCION = 3    # excluir foto si al menos 3 etiquetas
FRACCION_SIN_DETECCION = 0.3   # ... y al menos el 30 % de ellas no tienen detección cerca


def cajas_xyxy(texto: str, ancho: int, alto: int):
    """(clases, cajas xyxy en px). Acepta cajas (5 valores) y polígonos (segmentación)."""
    clases, cajas = [], []
    for linea in texto.splitlines():
        v = linea.split()
        if not v:
            continue
        nums = list(map(float, v[1:]))
        if len(nums) > 4:
            xs, ys = nums[0::2], nums[1::2]
            caja = [min(xs), min(ys), max(xs), max(ys)]
        else:
            x, y, w, h = nums
            caja = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
        clases.append(int(v[0]))
        cajas.append([caja[0] * ancho, caja[1] * alto, caja[2] * ancho, caja[3] * alto])
    return torch.tensor(clases, dtype=torch.long), torch.tensor(cajas, dtype=torch.float32).reshape(-1, 4)


def io_min(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Intersección sobre el área de la caja más chica (detecta cajas anidadas)."""
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / torch.min(area_a[:, None], area_b[None, :]).clamp(min=1e-6)


def auditar_imagen(yolo, imagen: Path, texto: str, imgsz: int):
    frame = cv2.imdecode(np.fromfile(str(imagen), np.uint8), cv2.IMREAD_COLOR)
    alto, ancho = frame.shape[:2]
    _, gt = cajas_xyxy(texto, ancho, alto)
    r = yolo.predict(frame, imgsz=imgsz, conf=CONF_BUSCAR, iou=0.5, agnostic_nms=True, verbose=False)[0]
    pred, conf, cls = r.boxes.xyxy.cpu(), r.boxes.conf.cpu(), r.boxes.cls.int().cpu()

    nuevas = []
    for i in torch.nonzero(conf >= CONF_AGREGAR).flatten().tolist():
        caja = pred[i:i + 1]
        if len(gt) and (box_iou(caja, gt).max() >= IOU_EXISTE or io_min(caja, gt).max() >= IOMIN_EXISTE):
            continue
        if any(io_min(caja, n[0]).max() >= IOMIN_EXISTE for n in nuevas):
            continue
        nuevas.append((caja, int(cls[i]), float(conf[i])))

    sin_det = int((box_iou(gt, pred).max(1).values < IOU_EXISTE).sum()) if len(gt) and len(pred) else len(gt)
    excluir = sin_det >= MIN_SIN_DETECCION and sin_det >= FRACCION_SIN_DETECCION * len(gt)
    return frame, gt, nuevas, sin_det, excluir


def dibujar(frame, gt, nuevas, titulo):
    t = max(2, frame.shape[1] // 250)
    for c in gt.int().tolist():
        cv2.rectangle(frame, c[:2], c[2:], (255, 0, 0), t)               # azul: etiqueta existente
    for caja, _, _ in nuevas:
        c = caja[0].int().tolist()
        cv2.rectangle(frame, c[:2], c[2:], (0, 220, 0), t)               # verde: etiqueta agregada
    k = 400 / max(frame.shape[:2])
    vista = cv2.resize(frame, (int(frame.shape[1] * k), int(frame.shape[0] * k)))
    lienzo = np.full((420, 400, 3), 255, np.uint8)
    lienzo[:vista.shape[0], :vista.shape[1]] = vista
    cv2.putText(lienzo, titulo[:60], (2, 414), 0, 0.35, (0, 0, 0), 1)
    return lienzo


def guardar_hojas(miniaturas, carpeta: Path, prefijo: str):
    carpeta.mkdir(parents=True, exist_ok=True)
    blanco = np.full((420, 400, 3), 255, np.uint8)
    for n in range(0, len(miniaturas), 16):
        grupo = miniaturas[n:n + 16]
        grupo += [blanco] * (-len(grupo) % 4)
        hoja = np.vstack([np.hstack(grupo[j:j + 4]) for j in range(0, len(grupo), 4)])
        cv2.imwrite(str(carpeta / f"{prefijo}_{n // 16:02d}.jpg"), hoja)


def main() -> None:
    p = argparse.ArgumentParser(description="Propone etiquetas faltantes y fotos con cajas corridas")
    p.add_argument("--modelo", type=Path, default=RAIZ / "models" / "best.pt")
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--hoja", type=Path, default=None, help="Carpeta para hojas de revisión visual")
    args = p.parse_args()

    yolo = YOLO(str(args.modelo))
    ruta_rech = CARPETA / "rechazadas_revision.csv"
    rechazadas = ({f["imagen"] for f in csv.DictReader(open(ruta_rech, encoding="utf-8"))}
                  if ruta_rech.exists() else set())
    agregadas, excluidas = [], []
    hojas_agregadas, hojas_excluidas = [], []
    for split in ("train", "valid"):
        for imagen in sorted((ORIGEN / split / "images").iterdir()):
            if imagen.suffix.lower() not in EXTENSIONES:
                continue
            texto = etiqueta_2clases(split, imagen, corregir=False)
            if texto is None:
                continue
            frame, gt, nuevas, sin_det, excluir = auditar_imagen(yolo, imagen, texto, args.imgsz)
            alto, ancho = frame.shape[:2]
            if excluir:
                excluidas.append({"split": split, "imagen": imagen.name, "etiquetas": len(gt),
                                  "sin_deteccion": sin_det})
                if args.hoja:
                    hojas_excluidas.append(dibujar(frame, gt, [], f"EXCLUIDA {imagen.name}"))
                continue
            if imagen.name in rechazadas:
                nuevas = []
            for caja, clase, conf in nuevas:
                x1, y1, x2, y2 = caja[0].tolist()
                agregadas.append({"split": split, "imagen": imagen.name, "clase": clase,
                                  "x": round((x1 + x2) / 2 / ancho, 6), "y": round((y1 + y2) / 2 / alto, 6),
                                  "w": round((x2 - x1) / ancho, 6), "h": round((y2 - y1) / alto, 6),
                                  "conf": round(conf, 3)})
            if nuevas and args.hoja:
                hojas_agregadas.append(dibujar(frame, gt, nuevas, f"+{len(nuevas)} {imagen.name}"))

    CARPETA.mkdir(parents=True, exist_ok=True)
    for nombre, filas, columnas in (
            ("agregadas.csv", agregadas, ["split", "imagen", "clase", "x", "y", "w", "h", "conf"]),
            ("excluidas.csv", excluidas, ["split", "imagen", "etiquetas", "sin_deteccion"])):
        with open(CARPETA / nombre, "w", newline="", encoding="utf-8") as f:
            escritor = csv.DictWriter(f, fieldnames=columnas)
            escritor.writeheader()
            escritor.writerows(filas)
    if args.hoja:
        guardar_hojas(hojas_agregadas, args.hoja, "agregadas")
        guardar_hojas(hojas_excluidas, args.hoja, "excluidas")
    fotos = len({(a["split"], a["imagen"]) for a in agregadas})
    print(f"Etiquetas agregadas: {len(agregadas)} en {fotos} fotos | fotos excluidas: {len(excluidas)}")
    print(f"Correcciones en {CARPETA}")


if __name__ == "__main__":
    main()
