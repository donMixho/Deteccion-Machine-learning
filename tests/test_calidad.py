"""Chequeo de calidad de foto: nítida pasa; borrosa, movida u oscura piden repetir."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.vision import calidad


def foto_nitida():
    """Textura con detalle fino en todas direcciones (como la piel de la fruta enfocada).

    Ruido suavizado: tiene estructura de unos pocos píxeles como una foto real (ruido píxel a
    píxel independiente no se comporta como una foto al moverse)."""
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.normal(0, 1, (600, 800)), (0, 0), 1.5)
    base = cv2.normalize(base, None, 40, 220, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)


class CalidadTests(unittest.TestCase):
    def test_foto_nitida_y_clara_pasa(self):
        self.assertIsNone(calidad.problema(foto_nitida()))

    def test_foto_desenfocada_pide_repetir(self):
        borrosa = cv2.GaussianBlur(foto_nitida(), (0, 0), 6)
        self.assertIn("borrosa", calidad.problema(borrosa))

    def test_foto_movida_pide_repetir(self):
        nucleo = np.zeros((25, 25), np.float32)
        nucleo[12, :] = 1 / 25   # barrido horizontal: conserva bordes horizontales, pierde los verticales
        movida = cv2.filter2D(foto_nitida(), -1, nucleo)
        self.assertIn("borrosa o movida", calidad.problema(movida))

    def test_foto_oscura_pide_repetir(self):
        oscura = (foto_nitida() * 0.15).astype(np.uint8)
        self.assertIn("oscura", calidad.problema(oscura))

    def test_foto_con_zona_clara_no_es_oscura(self):
        # Fondo oscuro (cinta negra) pero con fruta bien iluminada: no se rechaza por luz
        img = (foto_nitida() * 0.15).astype(np.uint8)
        img[200:400, 300:500] = foto_nitida()[200:400, 300:500]
        self.assertNotIn("oscura", calidad.problema(img) or "")

    def test_archivo_que_no_es_imagen_se_deja_al_analisis(self):
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "no_es_foto.jpg"
            ruta.write_bytes(b"x")
            self.assertIsNone(calidad.problema_archivo(ruta))

    def test_no_depende_de_la_resolucion(self):
        grande = cv2.resize(foto_nitida(), (3200, 2400), interpolation=cv2.INTER_NEAREST)
        self.assertIsNone(calidad.problema(grande))


if __name__ == "__main__":
    unittest.main()
