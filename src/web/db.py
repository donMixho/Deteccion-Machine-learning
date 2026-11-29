"""Base de datos SQLite de la plataforma (sin dependencias extra).

Una conexión por petición (flask.g). El hilo de análisis abre la suya con `conectar`.
"""
import sqlite3
from pathlib import Path

from flask import current_app, g

ESQUEMA = """
CREATE TABLE IF NOT EXISTS empresas (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    nombre      TEXT NOT NULL,
    tipo        TEXT NOT NULL CHECK (tipo IN ('plataforma','packing','productor','exportadora')),
    rut         TEXT,
    region      TEXT,
    plan        TEXT NOT NULL,
    lineas      INTEGER NOT NULL DEFAULT 1,
    activa      INTEGER NOT NULL DEFAULT 1,
    creada_en   TEXT NOT NULL,
    plan_vence  TEXT
);
CREATE TABLE IF NOT EXISTS usuarios (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    nombre        TEXT NOT NULL,
    email         TEXT NOT NULL UNIQUE COLLATE NOCASE,
    clave_hash    TEXT NOT NULL,
    rol           TEXT NOT NULL CHECK (rol IN ('admin','jefe_planta','operador','productor','exportador')),
    empresa_id    INTEGER NOT NULL REFERENCES empresas(id),
    activo        INTEGER NOT NULL DEFAULT 1,
    creado_en     TEXT NOT NULL,
    ultimo_acceso TEXT
);
CREATE TABLE IF NOT EXISTS lotes (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    codigo         TEXT NOT NULL UNIQUE,
    packing_id     INTEGER NOT NULL REFERENCES empresas(id),
    productor_id   INTEGER NOT NULL REFERENCES empresas(id),
    exportadora_id INTEGER REFERENCES empresas(id),
    variedad       TEXT NOT NULL,
    bins           INTEGER,
    linea          INTEGER NOT NULL DEFAULT 1,
    estado         TEXT NOT NULL DEFAULT 'recepcionado'
                   CHECK (estado IN ('recepcionado','en_analisis','por_aprobar','aprobado','rechazado')),
    conteo_manual  INTEGER,
    observacion    TEXT,
    certificado    TEXT UNIQUE,
    creado_por     INTEGER NOT NULL REFERENCES usuarios(id),
    revisado_por   INTEGER REFERENCES usuarios(id),
    creado_en      TEXT NOT NULL,
    revisado_en    TEXT
);
CREATE TABLE IF NOT EXISTS analisis (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    lote_id           INTEGER REFERENCES lotes(id),
    empresa_id        INTEGER NOT NULL REFERENCES empresas(id),
    usuario_id        INTEGER NOT NULL REFERENCES usuarios(id),
    tipo              TEXT NOT NULL CHECK (tipo IN ('foto','video')),
    nombre_archivo    TEXT NOT NULL,
    archivo_entrada   TEXT NOT NULL,
    archivo_resultado TEXT,
    miniatura         TEXT,
    estado            TEXT NOT NULL DEFAULT 'en_cola' CHECK (estado IN ('en_cola','procesando','listo','error')),
    mensaje_error     TEXT,
    sensibilidad      INTEGER NOT NULL,
    linea_conteo      INTEGER,
    total INTEGER, buena INTEGER, detalle INTEGER, no_pasa INTEGER, pudricion INTEGER, ids_vistos INTEGER,
    duracion_s        REAL,
    creado_en         TEXT NOT NULL,
    terminado_en      TEXT,
    -- Auditoría: con qué se obtuvo el resultado y sobre qué archivo exacto
    sha256_entrada    TEXT,
    modelo_version    TEXT,
    conf_usada        REAL,
    iou_usado         REAL,
    detecciones_json  TEXT,
    -- Muestra por bandeja: dos fotos (cara A y cara B, dando vuelta la fruta) con el mismo código
    bandeja           TEXT,
    cara              TEXT CHECK (cara IN ('A','B'))
);
CREATE TABLE IF NOT EXISTS solicitudes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    empresa_id      INTEGER NOT NULL REFERENCES empresas(id),
    usuario_id      INTEGER NOT NULL REFERENCES usuarios(id),
    plan_solicitado TEXT NOT NULL,
    estado          TEXT NOT NULL DEFAULT 'pendiente' CHECK (estado IN ('pendiente','aprobada','rechazada')),
    creada_en       TEXT NOT NULL,
    resuelta_en     TEXT
);
CREATE TABLE IF NOT EXISTS pagos (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    empresa_id    INTEGER NOT NULL REFERENCES empresas(id),
    usuario_id    INTEGER NOT NULL REFERENCES usuarios(id),
    plan          TEXT NOT NULL,
    buy_order     TEXT NOT NULL UNIQUE,
    neto          INTEGER NOT NULL,
    monto         INTEGER NOT NULL,
    estado        TEXT NOT NULL DEFAULT 'pendiente'
                  CHECK (estado IN ('pendiente','autorizado','rechazado','anulado','error')),
    token         TEXT UNIQUE,
    autorizacion  TEXT,
    tarjeta       TEXT,
    tipo_pago     TEXT,
    cuotas        INTEGER,
    creado_en     TEXT NOT NULL,
    resuelto_en   TEXT
);
CREATE INDEX IF NOT EXISTS ix_pagos_empresa ON pagos(empresa_id, creado_en);
CREATE INDEX IF NOT EXISTS ix_lotes_packing ON lotes(packing_id, creado_en);
CREATE INDEX IF NOT EXISTS ix_lotes_productor ON lotes(productor_id);
CREATE INDEX IF NOT EXISTS ix_lotes_exportadora ON lotes(exportadora_id, estado);
CREATE INDEX IF NOT EXISTS ix_analisis_lote ON analisis(lote_id);
CREATE INDEX IF NOT EXISTS ix_analisis_empresa ON analisis(empresa_id, creado_en);
"""

# Columnas agregadas después de la primera versión: (tabla, columna, definición). `inicializar` las
# agrega a las bases existentes; las bases nuevas ya las traen en ESQUEMA.
COLUMNAS_NUEVAS = [
    ("empresas", "plan_vence", "TEXT"),
    ("analisis", "sha256_entrada", "TEXT"),
    ("analisis", "modelo_version", "TEXT"),
    ("analisis", "conf_usada", "REAL"),
    ("analisis", "iou_usado", "REAL"),
    ("analisis", "detecciones_json", "TEXT"),
    ("analisis", "bandeja", "TEXT"),
    ("analisis", "cara", "TEXT CHECK (cara IN ('A','B'))"),
]

# Las vistas se recrean siempre (DROP + CREATE): así una base vieja toma la definición nueva.
VISTAS = """
DROP VIEW IF EXISTS v_lotes;
DROP VIEW IF EXISTS v_muestras;

-- Una fila por MUESTRA terminada: un análisis suelto, o una bandeja (cara A + cara B) que cuenta
-- una sola vez (son las mismas manzanas fotografiadas dos veces). Regla conservadora de la PEOR CARA:
--   total    = promedio de las dos caras (el conteo no es daño; promediar reduce el error de conteo)
--   no_pasa  = el MÁXIMO entre caras: un daño que solo se ve abajo no se diluye a la mitad
--   detalle  = el MÁXIMO entre caras, sin pasarse de lo que queda tras no_pasa
--   buena    = el resto
-- Los valores quedan con decimales (13 y 8 -> 10,5) y se redondean una sola vez, al sumar el lote:
-- redondear cada bandeja por separado inflaba el total.
CREATE VIEW v_muestras AS
SELECT id, lote_id, empresa_id, usuario_id, creado_en, bandeja, n_caras, total,
       CASE WHEN n_caras = 1 THEN buena_1 ELSE total - no_pasa - detalle END AS buena,
       detalle, no_pasa, MIN(pudricion_max, no_pasa) AS pudricion
FROM (SELECT *,
             CASE WHEN n_caras = 1 THEN detalle_1
                  ELSE MIN(detalle_max, MAX(total - no_pasa, 0)) END AS detalle
      FROM (SELECT MIN(id) AS id, MIN(lote_id) AS lote_id, MIN(empresa_id) AS empresa_id,
                   MIN(usuario_id) AS usuario_id, MIN(creado_en) AS creado_en, MIN(bandeja) AS bandeja,
                   COUNT(*) AS n_caras, AVG(total) AS total,
                   CASE WHEN COUNT(*) = 1 THEN MAX(no_pasa) ELSE MIN(MAX(no_pasa), AVG(total)) END AS no_pasa,
                   MAX(detalle) AS detalle_max, MAX(pudricion) AS pudricion_max,
                   MAX(buena) AS buena_1, MAX(detalle) AS detalle_1   -- análisis suelto: sus valores tal cual
            FROM analisis
            WHERE estado = 'listo'
            GROUP BY COALESCE(bandeja, 'analisis-' || id)));

-- Lote + nombres de las empresas + suma de sus muestras terminadas (redondeada a manzanas enteras)
CREATE VIEW v_lotes AS
SELECT l.*,
       k.nombre AS packing_nombre,
       p.nombre AS productor_nombre,
       x.nombre AS exportadora_nombre,
       COALESCE(m.n_analisis, 0) AS n_analisis,
       COALESCE(m.n_bandejas, 0) AS n_bandejas,
       COALESCE(m.total, 0)      AS total,
       COALESCE(m.buena, 0)      AS buena,
       COALESCE(m.detalle, 0)    AS detalle,
       COALESCE(m.no_pasa, 0)    AS no_pasa,
       COALESCE(m.pudricion, 0)  AS pudricion,
       (SELECT a2.id FROM analisis a2 WHERE a2.lote_id = l.id AND a2.miniatura IS NOT NULL
        ORDER BY a2.id DESC LIMIT 1) AS ultimo_analisis_id
FROM lotes l
JOIN empresas k ON k.id = l.packing_id
JOIN empresas p ON p.id = l.productor_id
LEFT JOIN empresas x ON x.id = l.exportadora_id
-- total = suma de las categorías ya redondeadas: así Buena + Con detalle + No pasa = total en el certificado
-- (en un análisis suelto ya es así: cada manzana contada tiene una categoría).
LEFT JOIN (SELECT lote_id, SUM(n_caras) AS n_analisis, COUNT(bandeja) AS n_bandejas,
                  CAST(ROUND(SUM(buena)) AS INTEGER) + CAST(ROUND(SUM(detalle)) AS INTEGER)
                  + CAST(ROUND(SUM(no_pasa)) AS INTEGER) AS total, CAST(ROUND(SUM(buena)) AS INTEGER) AS buena,
                  CAST(ROUND(SUM(detalle)) AS INTEGER) AS detalle, CAST(ROUND(SUM(no_pasa)) AS INTEGER) AS no_pasa,
                  CAST(ROUND(SUM(pudricion)) AS INTEGER) AS pudricion
           FROM v_muestras WHERE lote_id IS NOT NULL GROUP BY lote_id) m ON m.lote_id = l.id;
"""


def conectar(ruta: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(ruta), timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def inicializar(ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    con = conectar(ruta)
    try:
        con.execute("PRAGMA journal_mode = WAL")   # lecturas mientras el hilo de análisis escribe
        con.executescript(ESQUEMA)
        for tabla, columna, definicion in COLUMNAS_NUEVAS:   # bases creadas con una versión anterior
            if columna not in {f["name"] for f in con.execute(f"PRAGMA table_info({tabla})")}:
                con.execute(f"ALTER TABLE {tabla} ADD COLUMN {columna} {definicion}")
        con.executescript(VISTAS)
        con.execute("CREATE INDEX IF NOT EXISTS ix_analisis_bandeja ON analisis(bandeja)")
        con.commit()
    finally:
        con.close()


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = conectar(current_app.config["DB_RUTA"])
    return g.db


def cerrar_db(_exc=None) -> None:
    con = g.pop("db", None)
    if con is not None:
        con.close()


def uno(sql: str, params=()):
    return get_db().execute(sql, params).fetchone()


def todos(sql: str, params=()):
    return get_db().execute(sql, params).fetchall()


def valor(sql: str, params=(), defecto=0):
    fila = get_db().execute(sql, params).fetchone()
    return defecto if fila is None or fila[0] is None else fila[0]


def ejecutar(sql: str, params=()) -> int:
    con = get_db()
    cur = con.execute(sql, params)
    con.commit()
    return cur.lastrowid
