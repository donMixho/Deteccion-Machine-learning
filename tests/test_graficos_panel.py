"""Geometría de los gráficos y tendencias del panel del admin (sin base de datos)."""
import unittest
from datetime import date

from src.web import graficos
from src.web.negocio import semaforo
from src.web.rutas_admin import _tendencia


class GraficosPanelTests(unittest.TestCase):
    def test_hasta_30_dias_un_tramo_por_dia_y_90_dias_por_semana(self):
        hoy = date(2026, 11, 29)
        por_dia = {"2026-11-29": {"total": 10, "no_pasa": 2, "n": 1}, "2026-11-23": {"total": 5, "no_pasa": 0, "n": 1}}
        diarios = graficos.tramos(7, por_dia, hoy)
        self.assertEqual([t["total"] for t in diarios], [5, 0, 0, 0, 0, 0, 10])
        semanales = graficos.tramos(90, por_dia, hoy)
        self.assertEqual(len(semanales), 13)
        self.assertEqual(semanales[-1]["total"], 15)                 # la última semana suma ambos días
        self.assertEqual(sum(t["total"] for t in semanales), 15)     # nada se pierde al agrupar
        self.assertTrue(semanales[-1]["titulo"].startswith("Semana del"))

    def test_columnas_umbral_destaca_solo_lo_que_pasa_el_umbral(self):
        g = graficos.columnas_umbral([("a", 4.0, ""), ("b", 12.5, ""), ("c", None, "")], umbral=10.0)
        self.assertEqual([b["destacada"] for b in g["barras"]], [False, True, False])
        self.assertTrue(g["barras"][2]["vacia"])                     # sin muestras: sin barra
        self.assertGreater(g["ref"]["pct"], 0)
        self.assertLess(g["ref"]["pct"], 100)                       # el umbral siempre se ve

    def test_tendencia_dice_si_mejora_o_empeora(self):
        self.assertEqual(_tendencia(80.0, 75.0, "vs x", mejor="sube")["clase"], "mejor")
        self.assertEqual(_tendencia(12.0, 8.0, "vs x", mejor="baja")["clase"], "peor")
        self.assertEqual(_tendencia(120, 100, "vs x", relativo=True)["texto"], "+20,0 % vs x")
        self.assertEqual(_tendencia(80.0, 75.0, "vs x", mejor="sube")["texto"], "+5,0 pts vs x")
        self.assertEqual(_tendencia(5.0, None, "vs x")["clase"], "neutro")

    def test_semaforo_de_las_metas(self):
        self.assertEqual(semaforo(4.0, 5.0, 10.0)["clave"], "ok")
        self.assertEqual(semaforo(7.0, 5.0, 10.0)["clave"], "atencion")
        self.assertEqual(semaforo(12.0, 5.0, 10.0)["clave"], "revisar")
        self.assertEqual(semaforo(None, 5.0, 10.0)["texto"], "Sin datos")


if __name__ == "__main__":
    unittest.main()
