"""Rol Administrador: panel con datos reales, usuarios (admin y trabajador) y empresas.

La aprobación de lotes con firma (exclusiva del admin) está en rutas_lotes.revisar."""
import re
from datetime import datetime, timedelta

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from werkzeug.security import generate_password_hash

from src.web import graficos
from src.web.auth import rol_requerido, usuario_actual
from src.web.db import ejecutar, todos, uno, valor
from src.web.negocio import (ERROR_CONTEO_MAX, ERROR_CONTEO_META, ESPERA_APROBACION_MAX_H,
                             ESPERA_APROBACION_META_H, NO_PASA_MAX, NO_PASA_META, PERIODOS_PANEL, ROLES_ACTIVOS,
                             TIPOS_EMPRESA, ahora_iso, ingreso_mensual, planes_para, porcentaje, semaforo)

bp = Blueprint("admin", __name__, url_prefix="/admin")

EMAIL_VALIDO = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@bp.route("/")
@rol_requerido("admin")
def panel():
    """Panel para decidir, con datos reales de la base (PostgreSQL o SQLite).

    Todo se calcula sobre el período elegido (7, 30 o 90 días) y se compara con el período anterior
    del mismo largo. Cada KPI trae su meta (negocio.py) y un estado: En meta / Atención / Revisar."""
    dias = request.args.get("periodo", type=int)
    dias = dias if dias in PERIODOS_PANEL else 30
    ahora = datetime.now()
    desde = (ahora - timedelta(days=dias)).isoformat(timespec="seconds")
    desde_previo = (ahora - timedelta(days=2 * dias)).isoformat(timespec="seconds")
    actual, previo = _resumen(desde), _resumen(desde_previo, desde)
    anterior = f"vs {PERIODOS_PANEL[dias]} anteriores"

    por_aprobar = todos("""SELECT v.*, (SELECT MAX(a.terminado_en) FROM analisis a WHERE a.lote_id = v.id) AS listo_en
                           FROM v_lotes v WHERE v.estado = 'por_aprobar' ORDER BY v.creado_en""")
    # Espera desde que el lote quedó listo para revisar (último análisis terminado), en horas
    esperas =[(ahora - datetime.fromisoformat(l["listo_en"] or l["creado_en"])).total_seconds() / 3600
               for l in por_aprobar]
    validados = todos("""SELECT total, conteo_manual FROM v_lotes
                         WHERE conteo_manual > 0 AND revisado_en >= ?""", (desde,))
    error = (sum(abs(v["total"] - v["conteo_manual"]) / v["conteo_manual"] for v in validados)
             * 100 / len(validados)) if validados else None

    kpis = [
        {"etiqueta": "Manzanas contadas", "valor": graficos.num(actual["total"]),
         "tendencia": _tendencia(actual["total"], previo["total"], anterior, relativo=True, mejor=None),
         "ayuda": f"En {actual['lotes']} lote{'s' if actual['lotes'] != 1 else ''} y "
                  f"{actual['n']} muestra{'s' if actual['n'] != 1 else ''}. Mide el volumen recibido."},
        {"etiqueta": "Fruta buena", "valor": _pct(actual["pct_buena"]),
         "tendencia": _tendencia(actual["pct_buena"], previo["pct_buena"], anterior, mejor="sube"),
         "ayuda": "Parte de la fruta sin defectos. Si baja, revisa qué productores la hacen bajar."},
        {"etiqueta": "Fruta que no pasa", "valor": _pct(actual["pct_no_pasa"]),
         "estado": semaforo(actual["pct_no_pasa"], NO_PASA_META, NO_PASA_MAX),
         "tendencia": _tendencia(actual["pct_no_pasa"], previo["pct_no_pasa"], anterior, mejor="baja"),
         "ayuda": f"Meta: hasta {graficos.num(NO_PASA_META)} %. Sobre {graficos.num(NO_PASA_MAX)} %, "
                  "conversa con el productor antes de liquidar."},
        {"etiqueta": "Lotes por aprobar", "valor": str(len(por_aprobar)),
         "estado": semaforo(max(esperas) if esperas else 0, ESPERA_APROBACION_META_H, ESPERA_APROBACION_MAX_H),
         "tendencia": {"texto": f"El más antiguo espera {_horas(max(esperas))}" if esperas else "Nada pendiente",
                       "clase": "neutro", "icono": "reloj"},
         "ayuda": f"Esperan tu revisión y firma. Meta: ninguno espera más de {ESPERA_APROBACION_MAX_H} h."},
        {"etiqueta": "Error del conteo", "valor": _pct(error),
         "estado": semaforo(error, ERROR_CONTEO_META, ERROR_CONTEO_MAX),
         "tendencia": {"texto": (f"En {len(validados)} lote{'s' if len(validados) != 1 else ''} con conteo manual"
                                 if validados else "Sin conteos manuales en el período"),
                       "clase": "neutro", "icono": "info"},
         "ayuda": "Diferencia entre el modelo y tu conteo manual. Ingresa el conteo al aprobar para medirlo."},
    ]

    por_dia = {r["d"]: dict(r) for r in todos(
        """SELECT substr(creado_en, 1, 10) AS d, SUM(total) AS total, SUM(no_pasa) AS no_pasa, COUNT(*) AS n
           FROM v_muestras WHERE lote_id IS NOT NULL AND creado_en >= ? GROUP BY substr(creado_en, 1, 10)""",
        ((ahora - timedelta(days=dias)).date().isoformat(),))}
    tramos = graficos.tramos(dias, por_dia, ahora.date())
    cada = 1 if len(tramos) <= 14 else 5 if dias <= 30 else 2
    volumen = graficos.columnas(
        [(t["etiqueta"], t["total"], f"{t['titulo']}: {graficos.num(t['total'])} manzanas en {t['n']} muestras")
         for t in tramos], cada=cada)
    rechazo = graficos.columnas_umbral(
        [(t["etiqueta"], porcentaje(t["no_pasa"], t["total"]) if t["total"] else None,
          f"{t['titulo']}: {_pct(porcentaje(t['no_pasa'], t['total']))} no pasa "
          f"({graficos.num(t['no_pasa'])} de {graficos.num(t['total'])})" if t["total"] else f"{t['titulo']}: sin muestras")
         for t in tramos], NO_PASA_MAX, cada=cada)

    return render_template(
        "admin/panel.html", dias=dias, periodos=PERIODOS_PANEL, kpis=kpis, actual=actual,
        segmentos_periodo=graficos.segmentos(actual), volumen=volumen, rechazo=rechazo, tramos=tramos,
        semanal=dias > 30, productores=_por_productor(desde), umbral=NO_PASA_MAX, meta=NO_PASA_META,
        por_aprobar=list(zip(por_aprobar, (_horas(h) for h in esperas),
                             (semaforo(h, ESPERA_APROBACION_META_H, ESPERA_APROBACION_MAX_H) for h in esperas))),
        recientes=todos("""SELECT a.*, u.nombre AS usuario_nombre, l.codigo AS lote_codigo
                           FROM analisis a JOIN usuarios u ON u.id = a.usuario_id LEFT JOIN lotes l ON l.id = a.lote_id
                           ORDER BY a.creado_en DESC, a.id DESC LIMIT 8"""),
        sistema=_sistema())


def _resumen(desde: str, hasta: str = None) -> dict:
    """Suma de las muestras (bandeja = una vez) de los lotes en [desde, hasta)."""
    fila = uno(f"""SELECT COUNT(*) AS n, COUNT(DISTINCT lote_id) AS lotes, SUM(total) AS total, SUM(buena) AS buena,
                          SUM(detalle) AS detalle, SUM(no_pasa) AS no_pasa
                   FROM v_muestras WHERE lote_id IS NOT NULL AND creado_en >= ?{' AND creado_en < ?' if hasta else ''}""",
               (desde, hasta) if hasta else (desde,))
    r = {k: (fila[k] or 0) for k in ("n", "lotes", "total", "buena", "detalle", "no_pasa")}
    r["pct_buena"] = porcentaje(r["buena"], r["total"]) if r["total"] else None
    r["pct_no_pasa"] = porcentaje(r["no_pasa"], r["total"]) if r["total"] else None
    return r


def _por_productor(desde: str, maximo: int = 6) -> list:
    """Calidad por productor en el período, del que más rechazo tiene al que menos.

    Más de `maximo` productores: el resto se agrupa en "Otros" para no saturar la lista."""
    filas = [dict(f) for f in todos(
        """SELECT p.nombre, COUNT(DISTINCT l.id) AS lotes, SUM(m.total) AS total, SUM(m.buena) AS buena,
                  SUM(m.detalle) AS detalle, SUM(m.no_pasa) AS no_pasa
           FROM v_muestras m JOIN lotes l ON l.id = m.lote_id JOIN empresas p ON p.id = l.productor_id
           WHERE m.creado_en >= ? GROUP BY p.nombre""", (desde,)) if f["total"]]
    for f in filas:
        f["pct_no_pasa"] = porcentaje(f["no_pasa"], f["total"])
    filas.sort(key=lambda f: (-f["pct_no_pasa"], f["nombre"]))
    if len(filas) > maximo:
        resto = filas[maximo - 1:]
        otros = {"nombre": f"Otros ({len(resto)} productores)", **{k: sum(f[k] for f in resto)
                                                                   for k in ("lotes", "total", "buena", "detalle", "no_pasa")}}
        otros["pct_no_pasa"] = porcentaje(otros["no_pasa"], otros["total"])
        filas = filas[:maximo - 1] + [otros]
    for f in filas:
        f["segmentos"] = graficos.segmentos(f)
        f["estado"] = semaforo(f["pct_no_pasa"], NO_PASA_META, NO_PASA_MAX)
    return filas


def _pct(valor) -> str:
    return "—" if valor is None else f"{valor:.1f}".replace(".", ",") + " %"


def _horas(horas: float) -> str:
    return f"{horas:.0f} h" if horas < 48 else f"{horas / 24:.0f} días"


def _tendencia(actual, previo, comparado: str, relativo: bool = False, mejor=None) -> dict:
    """Cambio contra el período anterior. `mejor`: "sube", "baja" o None (ni bueno ni malo: volumen).

    Porcentajes: diferencia en puntos (pts). Cantidades (`relativo`): variación en %."""
    if actual is None or previo is None or (relativo and not previo):
        return {"texto": "Sin período anterior para comparar", "clase": "neutro", "icono": "igual"}
    cambio = (actual - previo) / previo * 100 if relativo else actual - previo
    unidad = " %" if relativo else " pts"
    if abs(cambio) < 0.05:
        return {"texto": f"Sin cambio {comparado}", "clase": "neutro", "icono": "igual"}
    direccion = "sube" if cambio > 0 else "baja"
    clase = "neutro" if mejor is None else ("mejor" if direccion == mejor else "peor")
    texto = f"{'+' if cambio > 0 else '−'}{abs(cambio):.1f}".replace(".", ",") + f"{unidad} {comparado}"
    return {"texto": texto, "clase": clase, "icono": direccion}


def _sistema() -> dict:
    """Con qué está funcionando la plataforma: base de datos, modelo y volumen de datos."""
    from src.utils.config import cargar_config
    from src.vision.modelos import version_modelo
    from src.web.analisis import MODELO
    try:
        modelo = version_modelo(MODELO, cargar_config().formato_inferencia) if MODELO.exists() else None
    except Exception:   # noqa: BLE001 - el panel no debe caerse por un problema de configuración
        modelo = None
    return {
        "motor": "PostgreSQL" if current_app.config["DB_MOTOR"] == "postgresql" else "SQLite local",
        "respaldo": current_app.config["DB_RESPALDO"], "error": current_app.config["DB_ERROR"],
        "modelo": modelo,
        "lotes": valor("SELECT COUNT(*) FROM lotes"),
        "analisis": valor("SELECT COUNT(*) FROM analisis"),
        "en_cola": valor("SELECT COUNT(*) FROM analisis WHERE estado IN ('en_cola', 'procesando')"),
        "usuarios": valor("SELECT COUNT(*) FROM usuarios WHERE activo = 1 AND rol IN ('admin', 'trabajador')"),
    }


@bp.route("/empresas", methods=["GET", "POST"])
@rol_requerido("admin")
def empresas():
    if request.method == "POST":
        nombre = request.form.get("nombre", "").strip()[:120]
        tipo = request.form.get("tipo", "")
        plan = request.form.get("plan", "")
        lineas = request.form.get("lineas", "1")
        lineas = int(lineas) if lineas.isdigit() and 1 <= int(lineas) <= 50 else 1
        if not nombre or tipo not in TIPOS_EMPRESA or tipo == "plataforma":
            flash("Completa el nombre y el tipo de empresa.", "error")
        elif plan not in planes_para(tipo):
            flash(f"El plan elegido no corresponde a una empresa de tipo {TIPOS_EMPRESA[tipo]}.", "error")
        else:
            ejecutar("""INSERT INTO empresas (nombre, tipo, rut, region, plan, lineas, creada_en)
                        VALUES (?, ?, ?, ?, ?, ?, ?)""",
                     (nombre, tipo, request.form.get("rut", "").strip()[:20] or None,
                      request.form.get("region", "").strip()[:60] or None, plan,
                      lineas if tipo == "packing" else 1, ahora_iso()))
            flash(f"Empresa «{nombre}» creada. Ahora crea sus usuarios.", "exito")
            return redirect(url_for("admin.empresas"))
    filas = todos("""SELECT e.*, (SELECT COUNT(*) FROM usuarios u WHERE u.empresa_id = e.id) AS n_usuarios
                     FROM empresas e WHERE e.tipo != 'plataforma' ORDER BY e.tipo, e.nombre""")
    return render_template("admin/empresas.html", empresas=filas, ingreso_mensual=ingreso_mensual,
                           planes_por_tipo={t: planes_para(t) for t in TIPOS_EMPRESA})


@bp.route("/empresas/<int:empresa_id>", methods=["POST"])
@rol_requerido("admin")
def editar_empresa(empresa_id):
    e = uno("SELECT * FROM empresas WHERE id = ? AND tipo != 'plataforma'", (empresa_id,))
    if e is None:
        flash("Empresa no encontrada.", "error")
        return redirect(url_for("admin.empresas"))
    if request.form.get("accion") == "estado":
        ejecutar("UPDATE empresas SET activa = ? WHERE id = ?", (0 if e["activa"] else 1, empresa_id))
        flash(f"«{e['nombre']}» {'desactivada' if e['activa'] else 'activada'}.", "info")
    else:
        plan = request.form.get("plan", e["plan"])
        lineas = request.form.get("lineas", str(e["lineas"]))
        lineas = int(lineas) if lineas.isdigit() and 1 <= int(lineas) <= 50 else e["lineas"]
        if plan not in planes_para(e["tipo"]):
            flash("Plan no válido para este tipo de empresa.", "error")
        else:
            ejecutar("UPDATE empresas SET plan = ?, lineas = ? WHERE id = ?",
                     (plan, lineas if e["tipo"] == "packing" else 1, empresa_id))
            flash(f"«{e['nombre']}» actualizada.", "exito")
    return redirect(url_for("admin.empresas"))


@bp.route("/usuarios", methods=["GET", "POST"])
@rol_requerido("admin")
def usuarios():
    empresas_activas = todos("""SELECT id, nombre, tipo FROM empresas
                                 WHERE activa = 1 AND tipo IN ('packing', 'plataforma') ORDER BY tipo, nombre""")
    if request.method == "POST":
        nombre = request.form.get("nombre", "").strip()[:80]
        email = request.form.get("email", "").strip().lower()[:120]
        clave = request.form.get("clave", "")
        rol = request.form.get("rol", "")
        empresa = uno("SELECT * FROM empresas WHERE id = ?", (request.form.get("empresa_id", type=int),))
        if not nombre or not EMAIL_VALIDO.match(email) or rol not in ROLES_ACTIVOS or empresa is None:
            flash("Completa nombre, correo válido, rol (Administrador o Trabajador) y empresa.", "error")
        elif empresa["tipo"] not in ROLES_ACTIVOS[rol]["tipos_empresa"]:
            tipos = " o ".join(TIPOS_EMPRESA[t] for t in ROLES_ACTIVOS[rol]["tipos_empresa"])
            flash(f"El rol {ROLES_ACTIVOS[rol]['nombre']} debe pertenecer a una empresa de tipo {tipos}.", "error")
        elif len(clave) < 8:
            flash("La contraseña debe tener al menos 8 caracteres.", "error")
        elif uno("SELECT 1 FROM usuarios WHERE email = ?", (email,)):
            flash("Ya existe un usuario con ese correo.", "error")
        else:
            ejecutar("""INSERT INTO usuarios (nombre, email, clave_hash, rol, empresa_id, creado_en)
                        VALUES (?, ?, ?, ?, ?, ?)""",
                     (nombre, email, generate_password_hash(clave), rol, empresa["id"], ahora_iso()))
            flash(f"Usuario {email} creado con rol {ROLES_ACTIVOS[rol]['nombre']}.", "exito")
            return redirect(url_for("admin.usuarios"))
    filas = todos("""SELECT u.*, e.nombre AS empresa_nombre,
                            (SELECT COUNT(*) FROM analisis a WHERE a.usuario_id = u.id) AS n_analisis
                     FROM usuarios u JOIN empresas e ON e.id = u.empresa_id
                     WHERE u.rol IN ('admin', 'trabajador') ORDER BY u.rol, u.nombre""")
    return render_template("admin/usuarios.html", usuarios=filas, empresas=empresas_activas)


@bp.route("/usuarios/<int:usuario_id>/estado", methods=["POST"])
@rol_requerido("admin")
def cambiar_estado_usuario(usuario_id):
    if usuario_id == usuario_actual()["id"]:
        flash("No puedes desactivar tu propia cuenta.", "error")
        return redirect(url_for("admin.usuarios"))
    u = uno("SELECT * FROM usuarios WHERE id = ?", (usuario_id,))
    if u is not None:
        ejecutar("UPDATE usuarios SET activo = ? WHERE id = ?", (0 if u["activo"] else 1, usuario_id))
        flash(f"{u['email']} {'desactivado' if u['activo'] else 'activado'}.", "info")
    return redirect(url_for("admin.usuarios"))
