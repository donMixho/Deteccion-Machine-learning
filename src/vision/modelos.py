"""Modelo YOLO cargado una sola vez (singleton) y exportación a ONNX / OpenVINO para CPU.

Cargar YOLO cuesta ~0,5-1 s; antes se pagaba en cada foto. Ahora hay una instancia por
(archivo, formato) que se recarga sola si el archivo cambia (p. ej. tras scripts/instalar_modelo.py).

Formatos (config.yaml -> formato_inferencia):
  pt        PyTorch (por defecto)
  onnx      ONNX Runtime  -> models/best.onnx
  openvino  Intel OpenVINO -> models/best_openvino_model/
Si el exportado no existe o es más viejo que el .pt (se reinstaló el modelo y no se volvió a
exportar), se usa el .pt y se avisa: así nunca corre un modelo desactualizado sin saberlo.

    python scripts/exportar_modelo.py --formato onnx --comparar   # exporta y mide velocidad y coincidencia
"""
import hashlib
import threading
from contextlib import contextmanager
from pathlib import Path

FORMATOS = ("pt", "onnx", "openvino")
_CACHE = {}          # str(ruta real) -> (mtime, modelo, candado)
_VERSIONES = {}      # str(ruta .pt) -> (mtime, versión)
_CANDADO = threading.Lock()


def _yolo(ruta: str):
    from ultralytics import YOLO   # diferido: torch se carga recién al usar el modelo
    return YOLO(ruta, task="detect")


def ruta_exportada(ruta_pt, formato: str) -> Path:
    ruta_pt = Path(ruta_pt)
    if formato == "onnx":
        return ruta_pt.with_suffix(".onnx")
    if formato == "openvino":
        return ruta_pt.parent / f"{ruta_pt.stem}_openvino_model"
    return ruta_pt


def _mtime(ruta: Path) -> float:
    if ruta.is_dir():   # OpenVINO: carpeta con .xml + .bin
        return max((p.stat().st_mtime for p in ruta.iterdir()), default=0.0)
    return ruta.stat().st_mtime


def resolver(ruta_pt, formato: str = "pt") -> Path:
    """Archivo que realmente se carga para ese formato (o el .pt si el exportado falta o quedó viejo)."""
    if formato not in FORMATOS:
        raise ValueError(f"formato_inferencia debe ser uno de {FORMATOS}, no {formato!r}")
    ruta_pt = Path(ruta_pt)
    if formato == "pt":
        return ruta_pt
    exportada = ruta_exportada(ruta_pt, formato)
    if not exportada.exists():
        print(f"Aviso: falta {exportada.name}; se usa {ruta_pt.name}. "
              f"Exporta con: python scripts/exportar_modelo.py --formato {formato}")
        return ruta_pt
    if ruta_pt.exists() and _mtime(exportada) < _mtime(ruta_pt):
        print(f"Aviso: {exportada.name} es más viejo que {ruta_pt.name} (se reinstaló el modelo); "
              f"se usa {ruta_pt.name}. Vuelve a exportar.")
        return ruta_pt
    return exportada


def cargar_modelo(ruta_pt, formato: str = "pt"):
    """(modelo, candado) compartidos. Se recarga si el archivo cambió desde la última carga."""
    real = resolver(ruta_pt, formato)
    clave = str(real.resolve()) if real.exists() else str(real)
    mtime = _mtime(real) if real.exists() else None
    with _CANDADO:
        entrada = _CACHE.get(clave)
        if entrada is None or entrada[0] != mtime:
            entrada = (mtime, _yolo(str(real)), threading.Lock())
            _CACHE[clave] = entrada
    return entrada[1], entrada[2]


@contextmanager
def modelo_en_uso(ruta_pt, formato: str = "pt"):
    """Presta el modelo compartido de a un usuario a la vez (predict no es seguro entre hilos)."""
    modelo, candado = cargar_modelo(ruta_pt, formato)
    with candado:
        yield modelo


def nuevo_modelo(ruta_pt, formato: str = "pt"):
    """Instancia propia, sin compartir. Para video: el tracker guarda estado entre frames y no
    debe mezclarse entre dos videos (en un video de minutos, cargar el modelo no pesa)."""
    return _yolo(str(resolver(ruta_pt, formato)))


def version_modelo(ruta_pt, formato: str = "pt") -> str:
    """Identificador auditable: nombre@sha256[:12] de los pesos .pt (+ formato si no es pt)."""
    ruta_pt = Path(ruta_pt)
    if not ruta_pt.exists():
        return ruta_pt.name
    clave, mtime = str(ruta_pt.resolve()), _mtime(ruta_pt)
    with _CANDADO:
        guardada = _VERSIONES.get(clave)
        if guardada is None or guardada[0] != mtime:
            guardada = (mtime, f"{ruta_pt.name}@{sha256_archivo(ruta_pt)[:12]}")
            _VERSIONES[clave] = guardada
    usado = resolver(ruta_pt, formato)
    return guardada[1] if usado == ruta_pt else f"{guardada[1]} ({formato})"


def sha256_archivo(ruta) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def exportar(ruta_pt, formato: str, imgsz: int) -> Path:
    """Exporta el .pt al formato pedido y devuelve la ruta.

    dynamic=True es obligatorio para contar igual que PyTorch: con tamaño fijo, una foto que no es
    cuadrada se rellena hasta 416x416 (PyTorch rellena lo mínimo) y la entrada cambia. Medido en
    94 fotos reales: fijo -> 24 fotos con otro conteo; dinámico -> 94/94 iguales, igual de rápido.
    """
    if formato not in ("onnx", "openvino"):
        raise ValueError("Solo se exporta a 'onnx' u 'openvino'")
    salida = Path(_yolo(str(ruta_pt)).export(format=formato, imgsz=imgsz, dynamic=True, verbose=False))
    destino = ruta_exportada(ruta_pt, formato)
    if salida.resolve() != destino.resolve():
        raise RuntimeError(f"Ultralytics exportó a {salida}, se esperaba {destino}")
    return destino


def limpiar_cache() -> None:
    """Para pruebas: olvida los modelos cargados."""
    with _CANDADO:
        _CACHE.clear()
        _VERSIONES.clear()
