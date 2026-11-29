"""Pruebas de la plataforma web: roles, permisos, flujo de un lote y reglas del negocio.

Usan un analizador simulado (no cargan YOLO) y una carpeta de datos temporal.
    python -m unittest tests.test_web -v
"""
import hashlib
import io
import json
import re
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.web import demo
from src.web.app import create_app
from src.web.db import conectar, inicializar
from src.web.negocio import SENSIBILIDADES, ingreso_mensual, nuevo_certificado
from werkzeug.security import generate_password_hash


def analizador_falso(tipo, entrada, carpeta, sensibilidad, linea, etiqueta, al_progreso):
    resultado = carpeta / ("resultado.webm" if tipo == "video" else "resultado.jpg")
    resultado.write_bytes(b"resultado")
    miniatura = carpeta / "miniatura.jpg"
    miniatura.write_bytes(b"miniatura")
    al_progreso(1.0)
    return {"contadas": 10, "ids_vistos": 12, "categorias": {"good": 6, "detalle": 3, "no_pasa": 1},
            "pudricion": 1, "resultado": resultado, "miniatura": miniatura,
            "modelo_version": "best.pt@0123456789ab", "conf": 0.35, "iou": 0.35,
            "detecciones": [{"caja": [1.0, 2.0, 30.0, 40.0], "clase": "apple", "conf": 0.91, "motivo": None,
                             "categoria": "good"},
                            {"caja": [0.0, 5.0, 8.0, 40.0], "clase": "apple", "conf": 0.6, "motivo": "cortada",
                             "categoria": None}]}


def jpg(imagen) -> bytes:
    return cv2.imencode(".jpg", imagen)[1].tobytes()


def foto_nitida() -> bytes:
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.normal(0, 1, (300, 400)), (0, 0), 1.5)
    return jpg(cv2.cvtColor(cv2.normalize(base, None, 40, 220, cv2.NORM_MINMAX).astype(np.uint8),
                            cv2.COLOR_GRAY2BGR))


def config(datos):
    # DATABASE_URL None: las pruebas usan SQLite aunque el equipo tenga DATABASE_URL definida
    return {"DATOS": datos, "TESTING": True, "COLA_SINCRONA": True, "ANALIZADOR": analizador_falso, "DEMO": True,
            "DATABASE_URL": None}


class PruebaWeb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plantilla = Path(tempfile.mkdtemp()) / "datos"
        app = create_app(config(cls.plantilla))
        demo.sembrar(app.config["DB_RUTA"], cls.plantilla, analizador=analizador_falso, avisar=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.plantilla.parent, ignore_errors=True)

    def setUp(self):
        self.raiz = Path(tempfile.mkdtemp())
        self.datos = self.raiz / "datos"
        shutil.copytree(self.plantilla, self.datos)
        self.app = create_app(config(self.datos))
        self.c = self.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.raiz, ignore_errors=True)

    # ------------------------------------------------------------ ayudas
    def db(self):
        return conectar(self.app.config["DB_RUTA"])

    def uno(self, sql, params=()):
        con = self.db()
        try:
            return con.execute(sql, params).fetchone()
        finally:
            con.close()

    def entrar(self, rol):
        r = self.c.get(f"/demo/{rol}")
        self.assertEqual(r.status_code, 302, rol)
        return r

    def entrar_con(self, email, clave="demo1234"):
        self.c.get("/ingresar")
        return self.c.post("/ingresar", data={"email": email, "clave": clave, "csrf": self.token()})

    def token(self):
        with self.c.session_transaction() as s:
            if "csrf" not in s:
                s["csrf"] = "token-de-prueba"
            return s["csrf"]

    def lote(self, condicion, params=()):
        return self.uno(f"SELECT * FROM v_lotes WHERE {condicion} ORDER BY id LIMIT 1", params)

    # ------------------------------------------------------------ público e ingreso
    def test_portada_muestra_los_dos_roles_sin_lista_de_planes(self):
        r = self.c.get("/")
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        for texto in ("Un servicio, tres clientes", "Administrador", "Trabajador", "0,914"):
            self.assertIn(texto, html)
        for texto in ("Planes", "Jefe de planta", "Operador"):
            self.assertNotIn(texto, html)

    def test_ingreso_con_clave_incorrecta_y_correcta(self):
        r = self.entrar_con("admin@losrobles.demo", "mala-clave")
        self.assertEqual(r.status_code, 401)
        r = self.entrar_con("ADMIN@losrobles.demo")             # el correo no distingue mayúsculas
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r.headers["Location"].endswith("/admin/"))

    def test_no_redirige_a_sitios_externos(self):
        self.c.get("/ingresar")
        r = self.c.post("/ingresar?next=//sitio-malo.com", data={"email": "admin@losrobles.demo", "clave": "demo1234",
                                                                  "csrf": self.token()})
        self.assertNotIn("sitio-malo", r.headers["Location"])

    def test_cada_rol_llega_a_su_panel(self):
        esperado = {"admin": "/admin/", "trabajador": "/planta/turno"}
        for rol, ruta in esperado.items():
            with self.subTest(rol=rol):
                r = self.entrar(rol)
                self.assertTrue(r.headers["Location"].endswith(ruta))
                self.assertEqual(self.c.get(ruta).status_code, 200)
                self.assertEqual(self.c.get("/lotes").status_code, 200)
                self.assertEqual(self.c.get("/lotes/nuevo").status_code, 200)

    def test_demo_y_ingreso_solo_ofrecen_dos_roles(self):
        html = self.c.get("/ingresar").get_data(as_text=True)
        self.assertIn("admin@losrobles.demo", html)
        self.assertIn("trabajador@losrobles.demo", html)
        for rol in ("productor", "exportador", "jefe_planta", "operador"):
            with self.subTest(rol=rol):
                self.assertEqual(self.c.get(f"/demo/{rol}").status_code, 404)

    # ------------------------------------------------------------ permisos
    def test_sin_sesion_pide_ingresar(self):
        r = self.c.get("/admin/")
        self.assertEqual(r.status_code, 302)
        self.assertIn("/ingresar", r.headers["Location"])

    def test_trabajador_no_entra_a_lo_del_admin(self):
        self.entrar("trabajador")
        for ruta in ("/admin/", "/admin/usuarios", "/admin/empresas"):
            with self.subTest(ruta=ruta):
                self.assertEqual(self.c.get(ruta).status_code, 403)

    def test_productor_exportador_y_pagos_desactivados(self):
        for ruta in ("/productor/", "/productor/plan", "/exportador/", "/pagos/iniciar"):
            with self.subTest(ruta=ruta):
                self.entrar("admin")
                self.assertEqual(self.c.get(ruta).status_code, 404)

    def test_la_base_solo_acepta_los_dos_roles(self):
        con = self.db()
        empresa = con.execute("SELECT id FROM empresas WHERE tipo = 'packing'").fetchone()[0]
        for rol in ("productor", "exportador", "jefe_planta", "operador"):
            with self.subTest(rol=rol), self.assertRaises(Exception):
                con.execute("""INSERT INTO usuarios (nombre, email, clave_hash, rol, empresa_id, creado_en)
                               VALUES ('X', ?, 'h', ?, ?, '2026')""", (f"{rol}@x.cl", rol, empresa))
            con.rollback()
        con.close()

    def test_trabajador_solo_ve_lotes_de_su_planta(self):
        propio = self.lote("packing_nombre = 'Packing Los Robles'")
        self.entrar_con("trabajador@valleverde.demo")
        self.assertEqual(self.c.get(f"/lotes/{propio['id']}").status_code, 404)    # otra planta
        self.assertNotIn(propio["codigo"], self.c.get("/lotes").get_data(as_text=True))
        self.entrar("trabajador")
        self.assertEqual(self.c.get(f"/lotes/{propio['id']}").status_code, 200)
        self.entrar("admin")
        self.assertEqual(self.c.get(f"/lotes/{propio['id']}").status_code, 200)    # el admin ve todo

    def test_archivos_protegidos_por_rol(self):
        lote = self.lote("ultimo_analisis_id IS NOT NULL")
        ruta = f"/archivos/{lote['ultimo_analisis_id']}/miniatura"
        self.assertEqual(self.c.get(ruta).status_code, 302)          # sin sesión
        self.entrar_con("trabajador@valleverde.demo")
        self.assertEqual(self.c.get(ruta).status_code, 404)          # trabajador de otra planta
        self.entrar("trabajador")
        r = self.c.get(ruta)
        self.assertEqual(r.status_code, 200)                         # su planta
        r.close()

    def test_post_sin_token_csrf_es_rechazado(self):
        lote = self.lote("estado = 'por_aprobar'")
        self.entrar("admin")
        r = self.c.post(f"/lotes/{lote['id']}/revisar", data={"accion": "aprobar"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.lote("id = ?", (lote["id"],))["estado"], "por_aprobar")

    # ------------------------------------------------------------ flujo del lote
    def test_flujo_completo_recepcion_aprobacion_y_certificado(self):
        productor = self.uno("SELECT id FROM empresas WHERE nombre = 'Agrícola El Manzano'")["id"]
        exportadora = self.uno("SELECT id FROM empresas WHERE nombre = 'Exportadora Andes Fruit'")["id"]
        self.entrar("trabajador")
        r = self.c.post("/lotes/nuevo", content_type="multipart/form-data", data={
            "csrf": self.token(), "productor_id": productor, "exportadora_id": exportadora, "variedad": "Gala",
            "bins": "12", "linea": "1", "sensibilidad": "normal",
            "archivo": (io.BytesIO(b"\xff\xd8 foto"), "bin.jpg")})
        self.assertEqual(r.status_code, 302)
        lote_id = int(r.headers["Location"].rsplit("/", 1)[-1])
        lote = self.lote("id = ?", (lote_id,))
        self.assertEqual((lote["estado"], lote["total"], lote["buena"]), ("por_aprobar", 10, 6))
        self.assertRegex(lote["codigo"], r"^L-\d{4}-\d{4}$")

        self.entrar("admin")
        r = self.c.post(f"/lotes/{lote_id}/revisar", data={"csrf": self.token(), "accion": "aprobar",
                                                            "conteo_manual": "9"})
        self.assertEqual(r.status_code, 302)
        lote = self.lote("id = ?", (lote_id,))
        self.assertEqual(lote["estado"], "aprobado")
        self.assertEqual(lote["conteo_manual"], 9)
        self.assertRegex(lote["certificado"], r"^AV-\d{4}-[A-Z2-9]{6}$")

        self.c.post("/salir", data={"csrf": self.token()})
        html = self.c.get(f"/verificar?codigo={lote['certificado'].lower()}").get_data(as_text=True)
        self.assertIn("Certificado válido", html)
        self.assertIn("No reemplaza la inspección", html)
        self.assertIn("No hay un certificado válido", self.c.get("/verificar?codigo=AV-0000-XXXXXX").get_data(as_text=True))

        self.entrar("trabajador")   # un lote aprobado ya no acepta muestras
        r = self.c.post(f"/lotes/{lote_id}/analisis", content_type="multipart/form-data",
                        data={"csrf": self.token(), "archivo": (io.BytesIO(b"x"), "otra.jpg")})
        self.assertEqual(r.status_code, 403)

    def test_rechazo_exige_motivo_y_reanalisis_vuelve_a_revision(self):
        lote = self.lote("estado = 'por_aprobar'")
        self.entrar("admin")
        self.c.post(f"/lotes/{lote['id']}/revisar", data={"csrf": self.token(), "accion": "rechazar"})
        self.assertEqual(self.lote("id = ?", (lote["id"],))["estado"], "por_aprobar")
        self.c.post(f"/lotes/{lote['id']}/revisar", data={"csrf": self.token(), "accion": "rechazar",
                                                           "observacion": "Repetir con más luz"})
        self.assertEqual(self.lote("id = ?", (lote["id"],))["estado"], "rechazado")
        self.entrar("trabajador")
        self.c.post(f"/lotes/{lote['id']}/analisis", content_type="multipart/form-data",
                    data={"csrf": self.token(), "archivo": (io.BytesIO(b"x"), "nueva.png")})
        self.assertEqual(self.lote("id = ?", (lote["id"],))["estado"], "por_aprobar")

    def test_formato_no_soportado(self):
        lote = self.lote("estado = 'por_aprobar'")
        self.entrar("trabajador")
        r = self.c.post(f"/lotes/{lote['id']}/analisis", content_type="multipart/form-data",
                        data={"csrf": self.token(), "archivo": (io.BytesIO(b"x"), "planilla.xlsx")}, follow_redirects=True)
        self.assertIn("Formato no soportado", r.get_data(as_text=True))

    def test_error_de_analisis_no_expone_rutas(self):
        def falla(tipo, entrada, *args):
            raise RuntimeError(f"No se pudo leer la imagen: {entrada}")
        self.app.extensions["cola"].analizador = falla
        lote = self.lote("estado = 'por_aprobar'")
        self.entrar("trabajador")
        self.c.post(f"/lotes/{lote['id']}/analisis", content_type="multipart/form-data",
                    data={"csrf": self.token(), "archivo": (io.BytesIO(b"no es una imagen"), "bin.jpg")})
        a = self.uno("SELECT * FROM analisis WHERE lote_id = ? ORDER BY id DESC LIMIT 1", (lote["id"],))
        self.assertEqual(a["estado"], "error")
        self.assertEqual(a["mensaje_error"], "El archivo no es una imagen válida o está dañado.")

    # ------------------------------------------------------------ usuarios y panel del admin
    def test_admin_crea_trabajador_y_solo_ofrece_dos_roles(self):
        packing = self.uno("SELECT id FROM empresas WHERE nombre = 'Packing Los Robles'")["id"]
        exportadora = self.uno("SELECT id FROM empresas WHERE tipo = 'exportadora'")["id"]
        self.entrar("admin")
        html = self.c.get("/admin/usuarios").get_data(as_text=True)
        self.assertIn('value="trabajador"', html)
        self.assertNotIn('value="productor"', html)
        casos = [("productor", packing, "Completa nombre"),            # rol desactivado
                 ("trabajador", exportadora, "debe pertenecer")]       # trabajador fuera de un packing
        for rol, empresa, mensaje in casos:
            with self.subTest(rol=rol):
                r = self.c.post("/admin/usuarios", follow_redirects=True, data={
                    "csrf": self.token(), "nombre": "X", "email": "x@demo.cl", "clave": "12345678", "rol": rol,
                    "empresa_id": empresa})
                self.assertIn(mensaje, r.get_data(as_text=True))
                self.assertIsNone(self.uno("SELECT 1 FROM usuarios WHERE email = 'x@demo.cl'"))
        self.c.post("/admin/usuarios", data={"csrf": self.token(), "nombre": "Nuevo", "email": "Nuevo@Demo.cl",
                                             "clave": "12345678", "rol": "trabajador", "empresa_id": packing})
        self.assertEqual(self.uno("SELECT rol FROM usuarios WHERE email = 'nuevo@demo.cl'")["rol"], "trabajador")
        self.c.post("/salir", data={"csrf": self.token()})
        self.assertTrue(self.entrar_con("nuevo@demo.cl", "12345678").headers["Location"].endswith("/planta/turno"))

    def test_panel_del_admin_muestra_datos_reales_de_la_base(self):
        por_aprobar = self.uno("SELECT COUNT(*) AS n FROM lotes WHERE estado = 'por_aprobar'")["n"]
        lotes = self.uno("SELECT COUNT(*) AS n FROM lotes")["n"]
        pendiente = self.lote("estado = 'por_aprobar'")
        self.entrar("admin")
        html = self.c.get("/admin/").get_data(as_text=True)
        motor = "PostgreSQL" if self.app.config["DB_MOTOR"] == "postgresql" else "SQLite local"
        self.assertIn(motor, html)                                    # motor de la base en uso
        self.assertRegex(html, rf"(?s)Lotes por aprobar</h2>.*?<div class=\"indicador-valor\">{por_aprobar}<")
        self.assertIn(f"{lotes} / ", html)                            # lotes / análisis en la tarjeta Sistema
        self.assertIn(pendiente["codigo"], html)                      # lista "Por aprobar", con su espera
        for texto in ("Fruta que no pasa", "Error del conteo", "Calidad por productor", "Ver datos en tabla"):
            self.assertIn(texto, html)

    def test_panel_del_admin_filtra_por_periodo(self):
        self.entrar("admin")
        for periodo, columnas in (("7", 7), ("30", 30), ("90", 13), ("999", 30)):   # 90 días = 13 semanas
            with self.subTest(periodo=periodo):
                html = self.c.get(f"/admin/?periodo={periodo}").get_data(as_text=True)
                elegido = {"999": "30"}.get(periodo, periodo)
                self.assertIn(f'periodo={elegido}" aria-current="true"', html)   # inválido -> 30 días
                grafico = html.split('aria-label="Manzanas contadas por', 1)[1].split('class="grafico-x"', 1)[0]
                self.assertEqual(grafico.count('class="col"'), columnas)

    def test_estados_y_orden_por_productor_en_el_panel(self):
        # Un lote reciente de "Agrícola Los Aromos" con 40 % que no pasa: debe quedar primero y en "Revisar"
        lote_id = self.lote_nuevo()
        con = self.db()
        aromos = con.execute("SELECT id FROM empresas WHERE nombre = 'Agrícola Los Aromos'").fetchone()[0]
        con.execute("UPDATE lotes SET productor_id = ? WHERE id = ?", (aromos, lote_id))
        con.commit()
        con.close()
        self.analizador_por_caras([(6, 0, 4)])
        self.c.post(f"/lotes/{lote_id}/analisis", content_type="multipart/form-data",
                    data={"csrf": self.token(), "archivo": (io.BytesIO(b"x"), "bin.jpg")})
        self.entrar("admin")
        html = self.c.get("/admin/?periodo=7").get_data(as_text=True)
        lista = html.split('class="lista-medidores"', 1)[1].split("</ul>", 1)[0]
        primero = re.search(r"<strong>([^<]+)</strong>", lista).group(1)
        self.assertEqual(primero, "Agrícola Los Aromos")
        self.assertIn("semaforo-revisar", lista.split("</li>", 1)[0])
        pct = float(re.search(r'lm-pct">([\d,]+) %', lista).group(1).replace(",", "."))
        self.assertGreater(pct, 10.0)                                 # sobre el máximo -> "Revisar"

    def test_descarga_csv(self):
        self.entrar("admin")
        r = self.c.get("/lotes.csv")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_data(as_text=True).startswith("\ufeffcodigo;fecha;packing"))
        codigo = self.lote("packing_nombre = 'Packing Los Robles'")["codigo"]
        self.entrar_con("trabajador@valleverde.demo")
        self.assertNotIn(codigo, self.c.get("/lotes.csv").get_data(as_text=True))   # otra planta: no lo ve

    # ------------------------------------------------------------ reglas del negocio
    def test_reglas_de_negocio(self):
        self.assertEqual(ingreso_mensual("packing", 3), 870000)
        self.assertEqual(ingreso_mensual("productor_basico"), 0)
        self.assertRegex(nuevo_certificado(2026), r"^AV-2026-[A-Z2-9]{6}$")

    def test_sensibilidad_normal_igual_al_detector(self):
        from src.vision.detector import CONF_DEFAULT, CONF_FOTO_DEFAULT
        self.assertEqual(SENSIBILIDADES["foto"]["normal"], 100 - round(CONF_FOTO_DEFAULT * 100))
        self.assertEqual(SENSIBILIDADES["video"]["normal"], 100 - round(CONF_DEFAULT * 100))

    def test_demo_crea_los_dos_roles_y_lotes_en_todos_los_estados(self):
        roles = {r["rol"] for r in self.db().execute("SELECT rol FROM usuarios")}
        self.assertEqual(roles, {"admin", "trabajador"})
        estados = {r["estado"] for r in self.db().execute("SELECT estado FROM lotes")}
        self.assertEqual(estados, {"recepcionado", "por_aprobar", "aprobado", "rechazado"})

    def test_cliente_webpay_usa_integracion_por_defecto_y_exige_llaves_en_produccion(self):
        # Los pagos están desactivados en la interfaz, pero el cliente sigue en el código para reactivarlos
        from src.web.webpay import ClienteWebpay
        c = ClienteWebpay(ambiente="integracion")
        self.assertTrue(c.es_prueba)
        self.assertIn("webpay3gint", c._url())
        with self.assertRaises(ValueError):
            ClienteWebpay(ambiente="produccion", comercio="", llave="")

    # ------------------------------------------------------------ recepción por bandeja, calidad y auditoría
    def lote_nuevo(self):
        """Lote recién recibido por el trabajador demo, sin análisis."""
        productor = self.uno("SELECT id FROM empresas WHERE nombre = 'Agrícola El Manzano'")["id"]
        self.entrar("trabajador")
        r = self.c.post("/lotes/nuevo", content_type="multipart/form-data", data={
            "csrf": self.token(), "productor_id": productor, "variedad": "Gala", "linea": "1"})
        return int(r.headers["Location"].rsplit("/", 1)[-1])

    def analizador_por_caras(self, resultados):
        """Cada llamada devuelve el siguiente (good, detalle, no_pasa) de la lista."""
        pendientes = iter(resultados)

        def analizar(tipo, entrada, carpeta, *args):
            r = analizador_falso(tipo, entrada, carpeta, *args[:3], lambda p: None)
            good, detalle, no_pasa = next(pendientes)
            return {**r, "contadas": good + detalle + no_pasa,
                    "categorias": {"good": good, "detalle": detalle, "no_pasa": no_pasa}, "pudricion": no_pasa}
        self.app.extensions["cola"].analizador = analizar

    def test_bandeja_cuenta_una_vez_con_el_dano_de_la_peor_cara(self):
        lote_id = self.lote_nuevo()
        # Cara A ve 1 "no pasa"; la cara B (fruta dada vuelta) ve 3. Peor cara: no pasa = 3 (no el promedio 2),
        # con detalle = 3, buena = el resto (4). Y la bandeja suma 10 manzanas, no 20.
        self.analizador_por_caras([(6, 3, 1), (4, 3, 3)])
        r = self.c.post(f"/lotes/{lote_id}/bandeja", content_type="multipart/form-data", data={
            "csrf": self.token(), "archivo_a": (io.BytesIO(b"x"), "bandeja1_a.jpg"),
            "archivo_b": (io.BytesIO(b"y"), "bandeja1_b.jpg")})
        self.assertEqual(r.status_code, 302)
        caras = self.db().execute("SELECT bandeja, cara FROM analisis WHERE lote_id = ? ORDER BY cara",
                                  (lote_id,)).fetchall()
        self.assertEqual([c["cara"] for c in caras], ["A", "B"])
        self.assertEqual(caras[0]["bandeja"], caras[1]["bandeja"])
        lote = self.lote("id = ?", (lote_id,))
        self.assertEqual((lote["total"], lote["buena"], lote["detalle"], lote["no_pasa"]), (10, 4, 3, 3))
        self.assertEqual((lote["n_analisis"], lote["n_bandejas"], lote["estado"]), (2, 1, "por_aprobar"))
        html = self.c.get(f"/lotes/{lote_id}").get_data(as_text=True)
        self.assertIn("Bandeja 1", html)
        self.assertIn("Consolidado (peor cara)", html)

    def test_peor_cara_no_infla_el_conteo_ni_pasa_del_total(self):
        # Caras con 13 y 8 manzanas (promedio 10,5): A = (0 buenas, 7 con detalle, 6 no pasa), B = (5, 2, 1).
        # Peor cara: no pasa 6, con detalle 7 pero solo caben 4,5 -> buena 0. Redondear cada bandeja inflaba
        # el conteo; dos bandejas iguales suman 21 (no 24) y las categorías cuadran con el total.
        lote_id = self.lote_nuevo()
        self.analizador_por_caras([(0, 7, 6), (5, 2, 1)] * 2)
        for _ in range(2):
            self.c.post(f"/lotes/{lote_id}/bandeja", content_type="multipart/form-data", data={
                "csrf": self.token(), "archivo_a": (io.BytesIO(b"x"), "a.jpg"), "archivo_b": (io.BytesIO(b"y"), "b.jpg")})
        lote = self.lote("id = ?", (lote_id,))
        self.assertEqual((lote["total"], lote["buena"], lote["detalle"], lote["no_pasa"]), (21, 0, 9, 12))
        self.assertIn("10,5", self.c.get(f"/lotes/{lote_id}").get_data(as_text=True))   # conteo exacto por bandeja

    def test_peor_cara_toma_el_dano_de_cualquier_cara(self):
        # El daño solo se ve en la cara B: con promedio se diluía a la mitad; con peor cara cuenta entero
        lote_id = self.lote_nuevo()
        self.analizador_por_caras([(10, 0, 0), (6, 0, 4)])
        self.c.post(f"/lotes/{lote_id}/bandeja", content_type="multipart/form-data", data={
            "csrf": self.token(), "archivo_a": (io.BytesIO(b"x"), "a.jpg"), "archivo_b": (io.BytesIO(b"y"), "b.jpg")})
        lote = self.lote("id = ?", (lote_id,))
        self.assertEqual((lote["total"], lote["buena"], lote["detalle"], lote["no_pasa"]), (10, 6, 0, 4))

    def test_analisis_suelto_no_cambia_con_la_regla_de_bandejas(self):
        lote_id = self.lote_nuevo()
        self.analizador_por_caras([(6, 3, 1)])
        self.c.post(f"/lotes/{lote_id}/analisis", content_type="multipart/form-data",
                    data={"csrf": self.token(), "archivo": (io.BytesIO(b"x"), "bin.jpg")})
        lote = self.lote("id = ?", (lote_id,))
        self.assertEqual((lote["total"], lote["buena"], lote["detalle"], lote["no_pasa"]), (10, 6, 3, 1))

    def test_bandeja_sin_cara_b_no_crea_nada(self):
        lote_id = self.lote_nuevo()
        r = self.c.post(f"/lotes/{lote_id}/bandeja", content_type="multipart/form-data", follow_redirects=True,
                        data={"csrf": self.token(), "archivo_a": (io.BytesIO(b"x"), "a.jpg")})
        self.assertIn("Falta la foto de la cara B", r.get_data(as_text=True))
        self.assertEqual(self.uno("SELECT COUNT(*) AS n FROM analisis WHERE lote_id = ?", (lote_id,))["n"], 0)

    def test_foto_borrosa_u_oscura_pide_repetir_y_no_se_analiza(self):
        lote_id = self.lote_nuevo()
        borrosa = jpg(np.full((300, 400, 3), 128, np.uint8))     # sin ningún borde
        oscura = jpg(np.full((300, 400, 3), 10, np.uint8))
        for contenido, texto in ((borrosa, "borrosa"), (oscura, "oscura")):
            with self.subTest(texto=texto):
                r = self.c.post(f"/lotes/{lote_id}/analisis", content_type="multipart/form-data",
                                follow_redirects=True,
                                data={"csrf": self.token(), "archivo": (io.BytesIO(contenido), "bin.jpg")})
                self.assertIn(texto, r.get_data(as_text=True))
        # Bandeja con la cara B borrosa: no queda ni la cara A
        r = self.c.post(f"/lotes/{lote_id}/bandeja", content_type="multipart/form-data", follow_redirects=True,
                        data={"csrf": self.token(), "archivo_a": (io.BytesIO(foto_nitida()), "a.jpg"),
                              "archivo_b": (io.BytesIO(borrosa), "b.jpg")})
        self.assertIn("cara B", r.get_data(as_text=True))
        self.assertEqual(self.uno("SELECT COUNT(*) AS n FROM analisis WHERE lote_id = ?", (lote_id,))["n"], 0)
        carpetas = list((self.datos / "analisis").iterdir())
        self.assertFalse(any(not any(c.iterdir()) for c in carpetas))   # no quedan carpetas vacías

    def test_cada_analisis_guarda_su_respaldo_de_auditoria(self):
        lote_id = self.lote_nuevo()
        contenido = foto_nitida()
        self.c.post(f"/lotes/{lote_id}/analisis", content_type="multipart/form-data",
                    data={"csrf": self.token(), "archivo": (io.BytesIO(contenido), "bin.jpg")})
        a = self.uno("SELECT * FROM analisis WHERE lote_id = ?", (lote_id,))
        self.assertEqual(a["estado"], "listo")
        self.assertEqual(a["sha256_entrada"], hashlib.sha256(contenido).hexdigest())
        self.assertEqual((a["modelo_version"], a["conf_usada"], a["iou_usado"]), ("best.pt@0123456789ab", 0.35, 0.35))
        detecciones = json.loads(a["detecciones_json"])
        self.assertEqual([d["motivo"] for d in detecciones], [None, "cortada"])
        r = self.c.get(f"/analisis/{a['id']}/detecciones.json")
        cuerpo = json.loads(r.get_data(as_text=True))
        self.assertEqual(cuerpo["sha256_original"], a["sha256_entrada"])
        self.assertEqual(len(cuerpo["detecciones"]), 2)
        self.entrar_con("trabajador@valleverde.demo")           # trabajador de otra planta: ni lo ve
        self.assertEqual(self.c.get(f"/analisis/{a['id']}/detecciones.json").status_code, 404)

    def test_el_certificado_exige_firma_del_admin(self):
        lote = self.lote("estado = 'por_aprobar'")
        self.entrar("trabajador")
        for accion in ("aprobar", "rechazar"):
            r = self.c.post(f"/lotes/{lote['id']}/revisar", data={"csrf": self.token(), "accion": accion,
                                                                   "observacion": "x"})
            self.assertEqual(r.status_code, 403)
        self.assertNotIn("Aprobar y emitir certificado", self.c.get(f"/lotes/{lote['id']}").get_data(as_text=True))
        self.assertIsNone(self.lote("id = ?", (lote["id"],))["certificado"])
        self.entrar("admin")
        self.assertIn("Aprobar y emitir certificado", self.c.get(f"/lotes/{lote['id']}").get_data(as_text=True))
        self.c.post(f"/lotes/{lote['id']}/revisar", data={"csrf": self.token(), "accion": "aprobar"})
        aprobado = self.lote("id = ?", (lote["id"],))
        admin = self.uno("SELECT id FROM usuarios WHERE email = 'admin@losrobles.demo'")
        self.assertEqual((aprobado["estado"], aprobado["revisado_por"]), ("aprobado", admin["id"]))
        self.assertIsNotNone(aprobado["revisado_en"])

    def test_csv_del_lote_trae_bandejas_y_auditoria(self):
        lote_id = self.lote_nuevo()
        self.analizador_por_caras([(6, 3, 1), (4, 3, 3)])
        self.c.post(f"/lotes/{lote_id}/bandeja", content_type="multipart/form-data", data={
            "csrf": self.token(), "archivo_a": (io.BytesIO(b"x"), "a.jpg"), "archivo_b": (io.BytesIO(b"y"), "b.jpg")})
        self.entrar("admin")
        html = self.c.get(f"/lotes/{lote_id}").get_data(as_text=True)
        self.assertIn(f"/lotes/{lote_id}/resultados.csv", html)
        r = self.c.get(f"/lotes/{lote_id}/resultados.csv")
        self.assertEqual(r.status_code, 200)
        filas = r.get_data(as_text=True).lstrip("\ufeff").splitlines()
        self.assertIn("sha256_original", filas[0])
        self.assertEqual(len(filas), 4)                         # encabezado + cara A + cara B + consolidado
        self.assertIn("peor cara A/B", filas[3])
        self.assertIn(";10;4;3;3;", filas[3])
        self.assertIn("best.pt@0123456789ab", filas[1])

    def test_base_existente_se_migra_sin_perder_datos(self):
        datos = self.raiz / "vieja"
        datos.mkdir()
        ruta = datos / "applevision.db"
        con = sqlite3.connect(ruta)
        con.executescript("""
            CREATE TABLE empresas (id INTEGER PRIMARY KEY AUTOINCREMENT, nombre TEXT NOT NULL, tipo TEXT NOT NULL,
                rut TEXT, region TEXT, plan TEXT NOT NULL, lineas INTEGER NOT NULL DEFAULT 1,
                activa INTEGER NOT NULL DEFAULT 1, creada_en TEXT NOT NULL);
            CREATE TABLE analisis (id INTEGER PRIMARY KEY AUTOINCREMENT, lote_id INTEGER, empresa_id INTEGER NOT NULL,
                usuario_id INTEGER NOT NULL, tipo TEXT NOT NULL, nombre_archivo TEXT NOT NULL,
                archivo_entrada TEXT NOT NULL, archivo_resultado TEXT, miniatura TEXT,
                estado TEXT NOT NULL DEFAULT 'en_cola', mensaje_error TEXT, sensibilidad INTEGER NOT NULL,
                linea_conteo INTEGER, total INTEGER, buena INTEGER, detalle INTEGER, no_pasa INTEGER,
                pudricion INTEGER, ids_vistos INTEGER, duracion_s REAL, creado_en TEXT NOT NULL, terminado_en TEXT);
            INSERT INTO analisis (empresa_id, usuario_id, tipo, nombre_archivo, archivo_entrada, sensibilidad, estado,
                                  total, buena, detalle, no_pasa, pudricion, creado_en)
            VALUES (1, 1, 'foto', 'vieja.jpg', 'x', 65, 'listo', 7, 5, 1, 1, 0, '2026-01-01T00:00:00');
            CREATE TABLE usuarios (id INTEGER PRIMARY KEY AUTOINCREMENT, nombre TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE, clave_hash TEXT NOT NULL,
                rol TEXT NOT NULL CHECK (rol IN ('admin','jefe_planta','operador','productor','exportador')),
                empresa_id INTEGER NOT NULL REFERENCES empresas(id), activo INTEGER NOT NULL DEFAULT 1,
                creado_en TEXT NOT NULL, ultimo_acceso TEXT);
            INSERT INTO empresas (nombre, tipo, plan, creada_en) VALUES ('P', 'packing', 'packing', '2026');
            INSERT INTO usuarios (id, nombre, email, clave_hash, rol, empresa_id, creado_en) VALUES
                (7, 'J', 'j@x.cl', 'h', 'jefe_planta', 1, '2026'), (8, 'O', 'o@x.cl', 'h', 'operador', 1, '2026');
        """)
        con.execute("INSERT INTO usuarios (id, nombre, email, clave_hash, rol, empresa_id, creado_en) "
                    "VALUES (9, 'P', 'p@x.cl', ?, 'productor', 1, '2026')", (generate_password_hash("demo1234"),))
        con.commit()
        con.close()
        app = create_app(config(datos))   # al iniciar, la web migra la base
        cliente = app.test_client()
        cliente.get("/ingresar")
        with cliente.session_transaction() as sesion:
            token = sesion["csrf"]
        r = cliente.post("/ingresar", data={"email": "p@x.cl", "clave": "demo1234", "csrf": token})
        self.assertEqual(r.status_code, 401)   # el productor legado no entra, aunque su clave sea correcta
        con = conectar(ruta)
        columnas = {f["name"] for f in con.execute("PRAGMA table_info(analisis)")}
        self.assertTrue({"sha256_entrada", "modelo_version", "conf_usada", "iou_usado", "detecciones_json",
                         "bandeja", "cara"} <= columnas)
        self.assertEqual(con.execute("SELECT total FROM v_muestras").fetchone()["total"], 7)
        roles = dict(con.execute("SELECT id, rol FROM usuarios").fetchall())   # mismos ids: las referencias siguen
        self.assertEqual(roles, {7: "admin", 8: "trabajador", 9: "productor"})
        con.execute("DELETE FROM usuarios WHERE id = 9")
        con.commit()
        con.close()
        inicializar(ruta)   # sin usuarios legados, la restricción se cierra a los 2 roles
        con = conectar(ruta)
        with self.assertRaises(sqlite3.IntegrityError):
            con.execute("INSERT INTO usuarios (nombre, email, clave_hash, rol, empresa_id, creado_en) "
                        "VALUES ('X', 'x@x.cl', 'h', 'productor', 1, '2026')")
        con.close()
        inicializar(ruta)   # idempotente: la segunda vez no cambia nada

    def test_base_demo_vieja_queda_igual_a_la_demo_nueva(self):
        """La base del servidor tenía jefe@/operador@ y cuentas de productor y exportadora: al arrancar,
        las cuentas deben quedar como dice el log (admin@ y trabajador@) sin perder lotes."""
        from src.web.demo import CUENTAS_DEMO, sincronizar
        datos = self.raiz / "demo_vieja"
        (datos / "analisis" / "rapido").mkdir(parents=True)
        ruta = datos / "applevision.db"
        con = sqlite3.connect(ruta)
        con.executescript("""
            CREATE TABLE empresas (id INTEGER PRIMARY KEY AUTOINCREMENT, nombre TEXT NOT NULL, tipo TEXT NOT NULL,
                rut TEXT, region TEXT, plan TEXT NOT NULL, lineas INTEGER NOT NULL DEFAULT 1,
                activa INTEGER NOT NULL DEFAULT 1, creada_en TEXT NOT NULL);
            CREATE TABLE usuarios (id INTEGER PRIMARY KEY AUTOINCREMENT, nombre TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE, clave_hash TEXT NOT NULL,
                rol TEXT NOT NULL CHECK (rol IN ('admin','jefe_planta','operador','productor','exportador')),
                empresa_id INTEGER NOT NULL REFERENCES empresas(id), activo INTEGER NOT NULL DEFAULT 1,
                creado_en TEXT NOT NULL, ultimo_acceso TEXT);
            INSERT INTO empresas (id, nombre, tipo, plan, creada_en) VALUES
                (1, 'AppleVision Chile', 'plataforma', 'interno', '2026'), (2, 'Packing Los Robles', 'packing', 'packing', '2026'),
                (3, 'Packing Valle Verde', 'packing', 'packing', '2026'), (4, 'Agrícola El Manzano', 'productor', 'productor_pro', '2026'),
                (5, 'Exportadora Andes Fruit', 'exportadora', 'exportadora', '2026'),
                (6, 'Agrícola Santa Rosa', 'productor', 'productor_basico', '2026');
            INSERT INTO usuarios (id, nombre, email, clave_hash, rol, empresa_id, creado_en) VALUES
                (1, 'A', 'admin@applevision.demo', 'h', 'admin', 1, '2026'), (2, 'J', 'jefe@losrobles.demo', 'h', 'jefe_planta', 2, '2026'),
                (3, 'O', 'operador@losrobles.demo', 'h', 'operador', 2, '2026'), (4, 'P', 'productor@elmanzano.demo', 'h', 'productor', 4, '2026'),
                (5, 'E', 'comercial@andesfruit.demo', 'h', 'exportador', 5, '2026'),
                (6, 'R', 'productor@santarosa.demo', 'h', 'productor', 6, '2026');
        """)
        con.close()
        inicializar(ruta)
        con = conectar(ruta)
        con.execute("""INSERT INTO lotes (codigo, packing_id, productor_id, variedad, creado_por, revisado_por, estado,
                       creado_en) VALUES ('L-1', 2, 4, 'Gala', 3, 2, 'aprobado', '2026')""")
        con.execute("""INSERT INTO analisis (lote_id, empresa_id, usuario_id, tipo, nombre_archivo, archivo_entrada,
                       sensibilidad, creado_en) VALUES (NULL, 4, 4, 'foto', 'f.jpg', 'analisis/rapido/entrada.jpg', 65, '2026')""")
        con.execute("INSERT INTO solicitudes (empresa_id, usuario_id, plan_solicitado, creada_en) VALUES (6, 6, 'productor_pro', '2026')")
        con.commit()
        con.close()

        cambios = sincronizar(ruta, datos, avisar=lambda *_: None)
        self.assertTrue(cambios)
        self.assertEqual(sincronizar(ruta, datos, avisar=lambda *_: None), [])   # idempotente
        con = conectar(ruta)
        usuarios = {r["email"]: (r["rol"], r["id"]) for r in con.execute("SELECT * FROM usuarios")}
        self.assertEqual(set(usuarios), {c["email"] for c in CUENTAS_DEMO.values()} | {"trabajador@valleverde.demo"})
        self.assertEqual(usuarios["admin@losrobles.demo"], ("admin", 2))        # el ex jefe: mismo id, mismo historial
        self.assertEqual(usuarios["trabajador@losrobles.demo"], ("trabajador", 3))
        lote = con.execute("SELECT creado_por, revisado_por FROM lotes WHERE codigo = 'L-1'").fetchone()
        self.assertEqual((lote["creado_por"], lote["revisado_por"]), (3, 2))     # el lote se conserva
        self.assertEqual(con.execute("SELECT COUNT(*) FROM analisis").fetchone()[0], 0)   # análisis rápido del productor
        self.assertEqual(con.execute("SELECT COUNT(*) FROM solicitudes").fetchone()[0], 0)
        self.assertFalse((datos / "analisis" / "rapido").exists())              # y su carpeta de archivos
        with self.assertRaises(sqlite3.IntegrityError):                         # la base ya no acepta productores
            con.execute("INSERT INTO usuarios (nombre, email, clave_hash, rol, empresa_id, creado_en) "
                        "VALUES ('X', 'x@x.cl', 'h', 'productor', 1, '2026')")
        con.close()


if __name__ == "__main__":
    unittest.main()
