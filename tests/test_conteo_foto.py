"""Reglas de conteo en fotos: manzanas cortadas por el borde y cajas duplicadas."""
import unittest

from src.vision.detector import fraccion_visible, motivos_descarte

ANCHO, ALTO = 1000, 800


class FraccionVisibleTests(unittest.TestCase):
    def test_manzana_completa(self):
        self.assertEqual(fraccion_visible(100, 100, 200, 200, ANCHO, ALTO), 1.0)

    def test_mitad_cortada_por_la_izquierda(self):
        self.assertAlmostEqual(fraccion_visible(0, 100, 50, 200, ANCHO, ALTO), 0.5)

    def test_cortada_por_abajo(self):
        self.assertAlmostEqual(fraccion_visible(100, 760, 200, 800, ANCHO, ALTO), 0.4)

    def test_redonda_tocando_el_borde_cuenta_como_completa(self):
        self.assertEqual(fraccion_visible(0, 100, 100, 200, ANCHO, ALTO), 1.0)


class MotivosDescarteTests(unittest.TestCase):
    def test_pocas_manzanas_separadas_se_cuentan_todas(self):
        cajas = [[100, 100, 200, 200], [300, 100, 400, 200], [500, 100, 600, 200]]
        self.assertEqual(motivos_descarte(cajas, [.9, .8, .7], ANCHO, ALTO), [None, None, None])

    def test_cortada_por_el_borde_no_se_cuenta(self):
        cajas = [[0, 100, 40, 200], [300, 100, 400, 200]]
        self.assertEqual(motivos_descarte(cajas, [.9, .9], ANCHO, ALTO), ["cortada", None])

    def test_caja_entre_dos_manzanas_es_duplicada(self):
        # Dos manzanas vecinas y una caja de menor confianza que abarca la mitad de cada una
        cajas = [[100, 100, 200, 200], [200, 100, 300, 200], [150, 100, 250, 200]]
        self.assertEqual(motivos_descarte(cajas, [.9, .9, .5], ANCHO, ALTO), [None, None, "duplicada"])

    def test_manzanas_solapadas_en_un_monton_se_conservan(self):
        # Solape parcial (30 %) entre vecinas: son dos manzanas reales
        cajas = [[100, 100, 200, 200], [170, 100, 270, 200]]
        self.assertEqual(motivos_descarte(cajas, [.9, .8], ANCHO, ALTO), [None, None])

    def test_la_mas_segura_gana_sin_importar_el_orden(self):
        cajas = [[150, 100, 250, 200], [100, 100, 200, 200], [200, 100, 300, 200]]
        self.assertEqual(motivos_descarte(cajas, [.4, .9, .9], ANCHO, ALTO), ["duplicada", None, None])

    def test_manzana_en_primer_plano_se_cuenta_aunque_toque_bordes(self):
        self.assertEqual(motivos_descarte([[0, 0, 1000, 600]], [.9], ANCHO, ALTO), [None])

    def test_video_no_descarta_cortadas(self):
        self.assertEqual(motivos_descarte([[0, 100, 40, 200]], [.9], ANCHO, ALTO, visible_min=0.0), [None])

    def test_sin_cajas(self):
        self.assertEqual(motivos_descarte([], [], ANCHO, ALTO), [])


if __name__ == "__main__":
    unittest.main()
