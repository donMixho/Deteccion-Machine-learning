# scripts/preparar_dataset_2clases.py
"""Arma el dataset de 2 clases (apple / damaged_apple) para entrenar la detección de daño.

Al unificar los datasets en images/ la clase damaged_apple del dataset 2 pasó a apple.
Este script la recupera sin tocar images/:
  - fotos del dataset 2 (prefijo as_): etiqueta original de data/01_raw/apple_sorting_original
    (las cajas son idénticas a las de images/; solo cambia la clase)
  - frames de cinta (dataset 1): etiqueta de images/, todas apple
  - fotos sin etiqueta (p. ej. las de Pexels en images/test): se omiten
  - correcciones de data/01_raw/correcciones_etiquetas (scripts/auditar_etiquetas.py):
    manzanas sin etiquetar que se agregan y fotos con cajas corridas que se excluyen (solo train/valid)
  - fotos de train casi idénticas (dHash) a una de valid/test se sacan de train: si no, valid y test
    miden memoria y no generalización (fuga entre particiones)
  - negativos de data/01_raw/negativos/<split> (hasta FRACCION_NEGATIVOS, sin NEGATIVOS_EXCLUIDOS): fotos SIN manzanas (pantuflas, tomates,
    COCO...) con etiqueta vacía, para que el modelo aprenda qué no es una manzana

Salida: data/02_processed/dataset_2clases/ (ignorada por git) con su data.yaml.

    python scripts/preparar_dataset_2clases.py
    yolo detect train data=data/02_processed/dataset_2clases/data.yaml model=yolo26n.pt epochs=50 patience=15 imgsz=416 batch=16 device=cpu project=runs name=apple_2clases
"""
import csv
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
ORIGEN = RAIZ / "images"
RAW_2CLASES = RAIZ / "data" / "01_raw" / "apple_sorting_original"
DESTINO = RAIZ / "data" / "02_processed" / "dataset_2clases"
CORRECCIONES = RAIZ / "data" / "01_raw" / "correcciones_etiquetas"
NEGATIVOS = RAIZ / "data" / "01_raw" / "negativos"
SPLITS = ("train", "valid", "test")
NOMBRES = ["apple", "damaged_apple"]
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DIST_DUPLICADA = 6   # bits distintos de 64 en el dHash: hasta aquí es la misma foto (recorte/compresión)

# Negativos (fotos sin manzanas) en train/valid: como máximo esta fracción de las fotos con manzanas.
# Con el 18 % y montones de cítricos, el modelo v2 dejó de ver manzanas reales en montones y canastos
# (prueba_07: de 17 a 0). Ultralytics recomienda 0-10 %. Test conserva todos: solo sirven para medir.
FRACCION_NEGATIVOS = 0.10
# Frutas redondas amarillas/naranjas en montón: demasiado parecidas a un montón de manzanas
# (enseñan "montón amarillo = no manzana"). Se excluyen de train/valid.
NEGATIVOS_EXCLUIDOS = {"neg_pexels_1271406.jpg", "neg_pexels_7585959.jpg", "neg_pexels_7542051.jpg",
                       "neg_pexels_11029994.jpg", "neg_pexels_12969291.jpg"}


def elegir_negativos(split: str, n_con_manzanas: int) -> list:
    """Negativos de data/01_raw/negativos/<split>: en test, todos; en train/valid, primero los difíciles
    de Pexels (pantuflas, zapatillas, tomates...) y luego COCO, hasta FRACCION_NEGATIVOS."""
    carpeta = NEGATIVOS / split
    todos = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXTENSIONES) if carpeta.exists() else []
    if split == "test":
        return todos
    candidatos = [p for p in todos if p.name not in NEGATIVOS_EXCLUIDOS]
    candidatos.sort(key=lambda p: (not p.name.startswith("neg_pexels_"), p.name))
    return candidatos[:round(FRACCION_NEGATIVOS * n_con_manzanas)]


def dhash(imagen: Path) -> np.ndarray:
    """Huella de 64 bits: compara el brillo de píxeles vecinos en una miniatura de 9x8."""
    gris = cv2.imdecode(np.fromfile(str(imagen), np.uint8), cv2.IMREAD_GRAYSCALE)
    gris = cv2.resize(gris, (9, 8), interpolation=cv2.INTER_AREA)
    return (gris[:, 1:] > gris[:, :-1]).flatten()


def cajas_sin_clase(texto: str) -> list:
    return sorted(" ".join(linea.split()[1:]) for linea in texto.splitlines() if linea.strip())


def leer_correcciones():
    """({(split, imagen): [líneas YOLO a agregar]}, {(split, imagen) excluidas})."""
    agregadas, excluidas = defaultdict(list), set()
    ruta = CORRECCIONES / "agregadas.csv"
    if ruta.exists():
        with open(ruta, newline="", encoding="utf-8") as f:
            for fila in csv.DictReader(f):
                agregadas[(fila["split"], fila["imagen"])].append(
                    f"{fila['clase']} {fila['x']} {fila['y']} {fila['w']} {fila['h']}")
    ruta = CORRECCIONES / "excluidas.csv"
    if ruta.exists():
        with open(ruta, newline="", encoding="utf-8") as f:
            excluidas = {(fila["split"], fila["imagen"]) for fila in csv.DictReader(f)}
    return agregadas, excluidas


def etiqueta_2clases(split: str, imagen: Path, corregir: bool = True, correcciones=None):
    """Texto de la etiqueta con 2 clases, o None si la foto no tiene etiqueta (o está excluida)."""
    etiqueta = ORIGEN / split / "labels" / (imagen.stem + ".txt")
    if not etiqueta.exists():
        return None
    texto = etiqueta.read_text(encoding="utf-8")
    if imagen.name.startswith("as_"):
        raw = RAW_2CLASES / split / "labels" / (imagen.stem[3:] + ".txt")
        texto_raw = raw.read_text(encoding="utf-8")
        if cajas_sin_clase(texto_raw) != cajas_sin_clase(texto):
            raise ValueError(f"Las cajas de {etiqueta.name} no coinciden con el dataset original; revisar antes de entrenar")
        texto = texto_raw
    # si no: cinta, una sola clase (apple = 0)
    if not corregir or split == "test":   # test queda intacto: es la referencia para comparar modelos
        return texto
    agregadas, excluidas = correcciones if correcciones is not None else leer_correcciones()
    if (split, imagen.name) in excluidas:
        return None
    extra = agregadas.get((split, imagen.name), [])
    return texto.rstrip("\n") + "\n" + "\n".join(extra) + "\n" if extra else texto


def main() -> None:
    if DESTINO.exists():
        shutil.rmtree(DESTINO)
    resumen = {}
    correcciones = leer_correcciones()
    huellas_eval = np.array([dhash(imagen) for split in ("valid", "test")
                             for imagen in sorted((ORIGEN / split / "images").iterdir())
                             if imagen.suffix.lower() in EXTENSIONES])
    for split in SPLITS:
        (DESTINO / split / "images").mkdir(parents=True)
        (DESTINO / split / "labels").mkdir(parents=True)
        clases, fotos, omitidas, duplicadas = Counter(), 0, 0, 0
        for imagen in sorted((ORIGEN / split / "images").iterdir()):
            if imagen.suffix.lower() not in EXTENSIONES:
                continue
            if split == "train" and (huellas_eval != dhash(imagen)).sum(1).min() <= DIST_DUPLICADA:
                duplicadas += 1
                continue
            texto = etiqueta_2clases(split, imagen, correcciones=correcciones)
            if texto is None:
                omitidas += 1
                continue
            shutil.copy2(imagen, DESTINO / split / "images" / imagen.name)
            (DESTINO / split / "labels" / (imagen.stem + ".txt")).write_text(texto, encoding="utf-8")
            clases.update(NOMBRES[int(linea.split()[0])] for linea in texto.splitlines() if linea.strip())
            fotos += 1
        negativos = elegir_negativos(split, fotos)
        for imagen in negativos:
            shutil.copy2(imagen, DESTINO / split / "images" / imagen.name)
            (DESTINO / split / "labels" / (imagen.stem + ".txt")).write_text("", encoding="utf-8")
        resumen[split] = (fotos, clases, omitidas, len(negativos), duplicadas)

    (DESTINO / "data.yaml").write_text(
        "# Generado por scripts/preparar_dataset_2clases.py (no editar a mano)\n"
        "train: train/images\nval: valid/images\ntest: test/images\n\n"
        f"nc: {len(NOMBRES)}\nnames: {NOMBRES}\n", encoding="utf-8")

    for split, (fotos, clases, omitidas, negativos, duplicadas) in resumen.items():
        print(f"{split:5}: {fotos} fotos | apple={clases['apple']} damaged_apple={clases['damaged_apple']}"
              f" | negativos={negativos}" + (f" | {omitidas} sin etiqueta o excluidas" if omitidas else "")
              + (f" | {duplicadas} casi iguales a valid/test, fuera de train" if duplicadas else ""))
    print(f"Dataset listo en {DESTINO}")


if __name__ == "__main__":
    main()
