"""Elige la confianza mínima y la cobertura de duplicadas para contar manzanas en fotos.

    python scripts/calibrar_conteo.py --modelo models/best.pt            # sobre valid (por defecto)

Compara el conteo de la app (motivos_descarte: sin duplicadas ni cortadas) con las etiquetas
contables de data/02_processed/dataset_2clases/<split> (las negativas deben dar 0).
Usar valid para elegir; test solo para el informe final.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.vision.detector import IOU_FOTO_DEFAULT, motivos_descarte  # noqa: E402
from src.vision.validar_fotos import contar_etiquetas  # noqa: E402

CONFS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
COBERTURAS = (0.6, 0.7, 0.8, 0.9, 1.01)   # 1.01 = filtro de duplicadas apagado


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrar conf y cobertura del conteo en fotos")
    p.add_argument("--modelo", type=Path, default=RAIZ / "models" / "best.pt")
    p.add_argument("--datos", type=Path, default=RAIZ / "data" / "02_processed" / "dataset_2clases")
    p.add_argument("--split", default="valid")
    p.add_argument("--imgsz", type=int, default=416)
    args = p.parse_args()

    yolo = YOLO(str(args.modelo))
    preds = []
    for imagen in sorted((args.datos / args.split / "images").iterdir()):
        etiqueta = args.datos / args.split / "labels" / (imagen.stem + ".txt")
        manual = contar_etiquetas(imagen, etiqueta.read_text(encoding="utf-8")) if etiqueta.exists() else 0
        frame = cv2.imdecode(np.fromfile(str(imagen), np.uint8), cv2.IMREAD_COLOR)
        r = yolo.predict(frame, imgsz=args.imgsz, conf=min(CONFS), iou=IOU_FOTO_DEFAULT,
                         agnostic_nms=True, verbose=False)[0]
        preds.append((frame.shape[1], frame.shape[0], r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), manual))

    negativas = np.array([manual == 0 for *_, manual in preds])
    print(f"{len(preds)} fotos ({int(negativas.sum())} sin manzanas) | split={args.split} | modelo={args.modelo.name}")
    print("conf  cobert   MAE  MAE_con MAE_sin  exceso faltan exactas  sin_manzanas_con_falsos")
    for conf in CONFS:
        for cobertura in COBERTURAS:
            errores = []
            for ancho, alto, xyxy, confs, manual in preds:
                k = confs >= conf
                motivos = motivos_descarte(xyxy[k], confs[k], ancho, alto, cobertura_max=cobertura)
                errores.append(sum(m is None for m in motivos) - manual)
            e = np.array(errores)
            print(f"{conf:.2f}  {cobertura:.2f}  {np.abs(e).mean():.3f}  {np.abs(e[~negativas]).mean():.3f}"
                  f"   {np.abs(e[negativas]).mean():.3f}   {e[e > 0].sum():5d}  {-e[e < 0].sum():5d}"
                  f"  {int((e == 0).sum()):5d}    {int((e[negativas] > 0).sum())}/{int(negativas.sum())}")


if __name__ == "__main__":
    main()
