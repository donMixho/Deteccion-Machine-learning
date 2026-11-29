"""Carga única del modelo (singleton), recarga al cambiar el archivo y uso del formato exportado."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from src.vision import modelos


class YoloFalso:
    creados = 0

    def __init__(self, ruta):
        YoloFalso.creados += 1
        self.ruta = ruta


class ModelosTests(unittest.TestCase):
    def setUp(self):
        modelos.limpiar_cache()
        YoloFalso.creados = 0
        self.tmp = tempfile.TemporaryDirectory()
        self.pt = Path(self.tmp.name) / "best.pt"
        self.pt.write_bytes(b"pesos v1")
        parche = mock.patch.object(modelos, "_yolo", YoloFalso)
        parche.start()
        self.addCleanup(parche.stop)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(modelos.limpiar_cache)

    def tocar(self, ruta, segundos):
        t = time.time() + segundos
        os.utime(ruta, (t, t))

    def test_se_carga_una_sola_vez(self):
        a, _ = modelos.cargar_modelo(self.pt)
        b, _ = modelos.cargar_modelo(self.pt)
        self.assertIs(a, b)
        self.assertEqual(YoloFalso.creados, 1)

    def test_se_recarga_si_se_instala_otro_modelo(self):
        a, _ = modelos.cargar_modelo(self.pt)
        self.pt.write_bytes(b"pesos v2")
        self.tocar(self.pt, 10)
        b, _ = modelos.cargar_modelo(self.pt)
        self.assertIsNot(a, b)

    def test_video_usa_instancia_propia(self):
        compartido, _ = modelos.cargar_modelo(self.pt)
        self.assertIsNot(modelos.nuevo_modelo(self.pt), compartido)

    def test_formato_exportado_se_usa_si_existe_y_esta_al_dia(self):
        onnx = self.pt.with_suffix(".onnx")
        onnx.write_bytes(b"onnx")
        self.tocar(onnx, 10)
        self.assertEqual(modelos.resolver(self.pt, "onnx"), onnx)
        modelo, _ = modelos.cargar_modelo(self.pt, "onnx")
        self.assertEqual(modelo.ruta, str(onnx))

    def test_exportado_viejo_o_faltante_vuelve_al_pt(self):
        self.assertEqual(modelos.resolver(self.pt, "openvino"), self.pt)   # falta
        onnx = self.pt.with_suffix(".onnx")
        onnx.write_bytes(b"onnx")
        self.tocar(onnx, -100)                                            # más viejo que el .pt
        self.assertEqual(modelos.resolver(self.pt, "onnx"), self.pt)

    def test_formato_desconocido_falla_claro(self):
        with self.assertRaises(ValueError):
            modelos.resolver(self.pt, "tensorrt")

    def test_version_identifica_los_pesos(self):
        v1 = modelos.version_modelo(self.pt)
        self.assertRegex(v1, r"^best\.pt@[0-9a-f]{12}$")
        self.pt.write_bytes(b"pesos v2")
        self.tocar(self.pt, 10)
        self.assertNotEqual(modelos.version_modelo(self.pt), v1)


if __name__ == "__main__":
    unittest.main()
