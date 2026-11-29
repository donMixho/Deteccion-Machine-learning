"""Base de datos de la plataforma: PostgreSQL (p. ej. Supabase) o SQLite local de respaldo.

- Con la variable de entorno DATABASE_URL (postgresql://usuario:clave@host:5432/postgres) se usa
  PostgreSQL. Si no está definida, o no responde al iniciar, se usa SQLite en web_data/applevision.db
  y la web lo avisa (panel del admin y consola). Ver `resolver_destino`.
- El resto de la app no cambia: el mismo SQL (con `?`), las filas se leen por nombre o por posición,
  y `lastrowid` funciona en los dos motores (en PostgreSQL vía INSERT ... RETURNING id).

Una conexión por petición (flask.g). El hilo de análisis abre la suya con `conectar`.
"""
import os
import re
import sqlite3
from decimal import Decimal
from pathlib import Path

from flask import current_app, g

# Roles: la base acepta exactamente admin y trabajador. En una base anterior, jefe_planta -> admin y
# operador -> trabajador; productor y exportador (roles legados, sin acceso) se aceptan SOLO mientras
# quede algún usuario con ellos: cuando no queda ninguno, la restricción se cierra a los 2 roles.
ROLES_BD = ("admin", "trabajador")
ROLES_LEGADOS = ("productor", "exportador")
ROLES_MIGRADOS = {"jefe_planta": "admin", "operador": "trabajador"}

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
    rol           TEXT NOT NULL CHECK (rol IN ('admin','trabajador')),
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

# Misma lógica que VISTAS: PostgreSQL usa LEAST/GREATEST donde SQLite usa MIN/MAX con dos argumentos.
VISTAS_PG = """
DROP VIEW IF EXISTS v_lotes;
DROP VIEW IF EXISTS v_muestras;

CREATE VIEW v_muestras AS
SELECT id, lote_id, empresa_id, usuario_id, creado_en, bandeja, n_caras, total,
       CASE WHEN n_caras = 1 THEN buena_1 ELSE total - no_pasa - detalle END AS buena,
       detalle, no_pasa, LEAST(pudricion_max, no_pasa) AS pudricion
FROM (SELECT b.*,
             CASE WHEN n_caras = 1 THEN detalle_1
                  ELSE LEAST(detalle_max, GREATEST(total - no_pasa, 0)) END AS detalle
      FROM (SELECT MIN(id) AS id, MIN(lote_id) AS lote_id, MIN(empresa_id) AS empresa_id,
                   MIN(usuario_id) AS usuario_id, MIN(creado_en) AS creado_en, MIN(bandeja) AS bandeja,
                   COUNT(*) AS n_caras, AVG(total) AS total,
                   CASE WHEN COUNT(*) = 1 THEN MAX(no_pasa) ELSE LEAST(MAX(no_pasa), AVG(total)) END AS no_pasa,
                   MAX(detalle) AS detalle_max, MAX(pudricion) AS pudricion_max,
                   MAX(buena) AS buena_1, MAX(detalle) AS detalle_1
            FROM analisis
            WHERE estado = 'listo'
            GROUP BY COALESCE(bandeja, 'analisis-' || id)) AS b) AS m;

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
LEFT JOIN (SELECT lote_id, SUM(n_caras) AS n_analisis, COUNT(bandeja) AS n_bandejas,
                  CAST(ROUND(SUM(buena)) AS INTEGER) + CAST(ROUND(SUM(detalle)) AS INTEGER)
                  + CAST(ROUND(SUM(no_pasa)) AS INTEGER) AS total, CAST(ROUND(SUM(buena)) AS INTEGER) AS buena,
                  CAST(ROUND(SUM(detalle)) AS INTEGER) AS detalle, CAST(ROUND(SUM(no_pasa)) AS INTEGER) AS no_pasa,
                  CAST(ROUND(SUM(pudricion)) AS INTEGER) AS pudricion
           FROM v_muestras WHERE lote_id IS NOT NULL GROUP BY lote_id) m ON m.lote_id = l.id;
"""


def _a_postgres(ddl: str) -> str:
    """El ESQUEMA de SQLite en dialecto PostgreSQL (una sola fuente de verdad para las tablas)."""
    return (ddl.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY")
               .replace(" REAL", " DOUBLE PRECISION")
               .replace(" COLLATE NOCASE", ""))   # los correos se guardan y se buscan en minúsculas


# ------------------------------------------------------------------ PostgreSQL
class Fila:
    """Se comporta como sqlite3.Row: fila["total"] y fila[0]; al recorrerla da los VALORES; dict(fila) da
    {columna: valor}; en Jinja, fila.total. Los Decimal de PostgreSQL (AVG, ROUND) pasan a float."""

    __slots__ = ("_nombres", "_valores", "_indice")

    def __init__(self, nombres, valores):
        self._nombres = tuple(nombres)
        self._valores = tuple(float(v) if isinstance(v, Decimal) else v for v in valores)
        self._indice = {n: i for i, n in reversed(list(enumerate(self._nombres)))}   # nombre repetido: el primero

    def __getitem__(self, clave):
        return self._valores[clave] if isinstance(clave, (int, slice)) else self._valores[self._indice[clave]]

    def keys(self):
        return list(self._nombres)

    def __iter__(self):
        return iter(self._valores)

    def __len__(self):
        return len(self._valores)

    def __eq__(self, otra):
        return isinstance(otra, Fila) and otra._nombres == self._nombres and otra._valores == self._valores

    __hash__ = None

    def __repr__(self):
        return f"Fila({dict(zip(self._nombres, self._valores))!r})"


def _fabrica_filas(cursor):
    nombres = [c.name for c in cursor.description] if cursor.description else []
    return lambda valores: Fila(nombres, valores)


def traducir_sql(sql: str):
    """SQL de la app (estilo SQLite) -> PostgreSQL. Devuelve (sql, agrega_returning).

    - `?` -> `%s` y `%` literal -> `%%` (fuera de comillas): psycopg usa el estilo %s.
    - LIKE -> ILIKE: en SQLite LIKE no distingue mayúsculas; en PostgreSQL sí.
    - INSERT sin RETURNING -> agrega RETURNING id, para que `lastrowid` funcione igual.
    """
    salida, en_comillas = [], False
    for c in sql:
        if c == "'":
            en_comillas = not en_comillas
            salida.append(c)
        elif not en_comillas and c == "?":
            salida.append("%s")
        elif not en_comillas and c == "%":
            salida.append("%%")
        else:
            salida.append(c)
    sql = re.sub(r"\bLIKE\b", "ILIKE", "".join(salida), flags=re.IGNORECASE)
    returning = bool(re.match(r"\s*INSERT\s", sql, re.IGNORECASE)) and "RETURNING" not in sql.upper()
    return (sql.rstrip().rstrip(";") + " RETURNING id") if returning else sql, returning


class CursorPG:
    def __init__(self, cursor, lastrowid=None):
        self._cur, self.lastrowid = cursor, lastrowid

    def fetchone(self):
        return self._cur.fetchone()

    def fetchall(self):
        return self._cur.fetchall()

    def __iter__(self):
        return iter(self._cur.fetchall())

    @property
    def rowcount(self):
        return self._cur.rowcount


class ConexionPG:
    """Conexión PostgreSQL con la misma interfaz que usa la app de sqlite3.Connection."""
    motor = "postgresql"

    def __init__(self, url: str):
        import psycopg   # diferido: solo hace falta si se usa PostgreSQL
        # prepare_threshold=None: sin sentencias preparadas, compatible con el pooler de Supabase (pgbouncer)
        self._con = psycopg.connect(url, row_factory=_fabrica_filas, connect_timeout=10, prepare_threshold=None)

    def execute(self, sql: str, params=()):
        sql_pg, returning = traducir_sql(sql)
        cur = self._con.cursor()
        cur.execute(sql_pg, tuple(params) if params else None)
        return CursorPG(cur, cur.fetchone()[0] if returning else None)

    def executescript(self, script: str) -> None:
        self._con.execute(script)   # sin parámetros, PostgreSQL acepta varias sentencias juntas

    def commit(self):
        self._con.commit()

    def rollback(self):
        self._con.rollback()

    def close(self):
        self._con.close()


# ------------------------------------------------------------------ elegir motor
def es_postgres(destino) -> bool:
    return isinstance(destino, str) and destino.startswith(("postgres://", "postgresql://"))


def resolver_destino(url, ruta_sqlite: Path) -> dict:
    """Decide la base: PostgreSQL si `url` responde; si no, SQLite local de respaldo.

    {"destino": url o ruta, "motor": "postgresql" | "sqlite", "respaldo": True si había URL pero falló}.
    Si cae al respaldo, lo avisa: los datos quedan en ese equipo hasta que PostgreSQL vuelva."""
    if url:
        try:
            ConexionPG(url).close()
            return {"destino": url, "motor": "postgresql", "respaldo": False, "error": None}
        except Exception as e:   # noqa: BLE001 - cualquier falla de red o credenciales -> respaldo local
            error = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            print(f"AVISO: no se pudo conectar a PostgreSQL (DATABASE_URL); se usa SQLite local de respaldo. {error}")
            return {"destino": ruta_sqlite, "motor": "sqlite", "respaldo": True, "error": error}
    return {"destino": ruta_sqlite, "motor": "sqlite", "respaldo": False, "error": None}


def url_desde_entorno():
    """DATABASE_URL del entorno o del archivo .env del proyecto (el entorno manda sobre .env)."""
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    except ImportError:   # python-dotenv es opcional: sin él solo cuenta el entorno
        pass
    return (os.environ.get("DATABASE_URL") or "").strip() or None


def conectar(destino):
    """Conexión al destino: URL de PostgreSQL o ruta de un archivo SQLite."""
    if es_postgres(destino):
        return ConexionPG(destino)
    con = sqlite3.connect(str(destino), timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


# ------------------------------------------------------------------ esquema y migraciones
def _columnas(con, tabla: str, postgres: bool) -> set:
    if postgres:
        return {f["column_name"] for f in con.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = ? AND table_schema = current_schema()",
            (tabla,))}
    return {f["name"] for f in con.execute(f"PRAGMA table_info({tabla})")}


def _migrar_roles(con, postgres: bool) -> None:
    """Deja la restricción del rol en admin y trabajador (+ los roles legados que aún tengan usuarios).

    Bases de la versión con 5 roles: jefe_planta -> admin, operador -> trabajador. SQLite no permite
    cambiar un CHECK: se rehace la tabla copiando los datos con sus ids, así las referencias de lotes y
    análisis siguen válidas. Idempotente: si la restricción ya es la que corresponde, no hace nada."""
    presentes = {r[0] for r in con.execute("SELECT DISTINCT rol FROM usuarios")}
    presentes = {ROLES_MIGRADOS.get(r, r) for r in presentes}
    deseados = list(ROLES_BD) + [r for r in ROLES_LEGADOS if r in presentes]
    lista = ", ".join(f"'{r}'" for r in deseados)
    caso = "CASE rol " + " ".join(f"WHEN '{v}' THEN '{n}'" for v, n in ROLES_MIGRADOS.items()) + " ELSE rol END"
    por_migrar = any(r in ROLES_MIGRADOS for r in {r[0] for r in con.execute("SELECT DISTINCT rol FROM usuarios")})

    if postgres:
        definiciones = [f[0] for f in con.execute(
            """SELECT pg_get_constraintdef(oid) FROM pg_constraint
               WHERE conrelid = 'usuarios'::regclass AND contype = 'c' AND conname = 'usuarios_rol_check'""")]
        actuales = set(re.findall(r"'([a-z_]+)'", definiciones[0])) if definiciones else set()
        if actuales == set(deseados) and not por_migrar:
            return
        con.execute("ALTER TABLE usuarios DROP CONSTRAINT IF EXISTS usuarios_rol_check")
        con.execute(f"UPDATE usuarios SET rol = {caso}")
        con.execute(f"ALTER TABLE usuarios ADD CONSTRAINT usuarios_rol_check CHECK (rol IN ({lista}))")
        return

    sql = con.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'usuarios'").fetchone()[0]
    clausula = re.search(r"CHECK\s*\(\s*rol\s+IN\s*\(([^)]*)\)\s*\)", sql)
    actuales = set(re.findall(r"'([a-z_]+)'", clausula.group(1))) if clausula else set()
    if actuales == set(deseados) and not por_migrar:
        return
    nueva = re.sub(r"CHECK\s*\(\s*rol\s+IN\s*\([^)]*\)\s*\)", f"CHECK (rol IN ({lista}))", sql, count=1)
    # Tras una reconstrucción anterior SQLite guarda el nombre entre comillas: CREATE TABLE "usuarios"
    nueva = re.sub(r'CREATE TABLE\s+"?usuarios"?', "CREATE TABLE usuarios_nueva", nueva, count=1)
    nombres = [f["name"] for f in con.execute("PRAGMA table_info(usuarios)")]
    columnas = ", ".join(nombres)
    seleccion = ", ".join(f"{caso} AS rol" if c == "rol" else c for c in nombres)
    con.commit()
    con.execute("PRAGMA foreign_keys = OFF")
    try:
        con.executescript(f"""
            DROP VIEW IF EXISTS v_lotes; DROP VIEW IF EXISTS v_muestras;
            BEGIN;
            {nueva};
            INSERT INTO usuarios_nueva ({columnas}) SELECT {seleccion} FROM usuarios;
            DROP TABLE usuarios;
            ALTER TABLE usuarios_nueva RENAME TO usuarios;
            COMMIT;""")
    finally:
        con.execute("PRAGMA foreign_keys = ON")


def inicializar(destino) -> None:
    """Crea o actualiza el esquema (idempotente): tablas, columnas nuevas, roles y vistas."""
    postgres = es_postgres(destino)
    if not postgres:
        Path(destino).parent.mkdir(parents=True, exist_ok=True)
    con = conectar(destino)
    try:
        if postgres:
            con.executescript(_a_postgres(ESQUEMA))
            con.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_usuarios_email ON usuarios (lower(email))")
        else:
            con.execute("PRAGMA journal_mode = WAL")   # lecturas mientras el hilo de análisis escribe
            con.executescript(ESQUEMA)
        for tabla, columna, definicion in COLUMNAS_NUEVAS:   # bases creadas con una versión anterior
            if columna not in _columnas(con, tabla, postgres):
                con.execute(f"ALTER TABLE {tabla} ADD COLUMN {columna} "
                            f"{definicion.replace('REAL', 'DOUBLE PRECISION') if postgres else definicion}")
        _migrar_roles(con, postgres)
        con.executescript(VISTAS_PG if postgres else VISTAS)
        con.execute("CREATE INDEX IF NOT EXISTS ix_analisis_bandeja ON analisis(bandeja)")
        con.commit()
    finally:
        con.close()


def reiniciar(destino) -> None:
    """Borra todos los datos de la plataforma (lo usa --reiniciar-demo). En PostgreSQL elimina las tablas."""
    if es_postgres(destino):
        con = conectar(destino)
        try:
            con.executescript("""DROP VIEW IF EXISTS v_lotes; DROP VIEW IF EXISTS v_muestras;
                                 DROP TABLE IF EXISTS pagos, solicitudes, analisis, lotes, usuarios, empresas CASCADE;""")
            con.commit()
        finally:
            con.close()
        return
    ruta = Path(destino)
    for sufijo in ("", "-wal", "-shm"):
        Path(str(ruta) + sufijo).unlink(missing_ok=True)


def get_db():
    """Conexión de la petición actual (se cierra sola al terminar la petición)."""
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
