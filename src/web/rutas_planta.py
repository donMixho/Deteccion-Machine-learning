"""Rol Trabajador: su turno (muestras del día y lotes activos de su planta).

El panel de planta y la gestión del equipo, que antes eran del jefe de planta, son del admin.
"""
from datetime import date

from flask import Blueprint, render_template

from src.web.auth import rol_requerido, usuario_actual
from src.web.db import todos, uno

bp = Blueprint("planta", __name__, url_prefix="/planta")


@bp.route("/turno")
@rol_requerido("trabajador")
def turno():
    usuario = usuario_actual()
    hoy = date.today().isoformat()
    return render_template(
        "planta/turno.html",
        hoy=uno("""SELECT COUNT(*) AS n, COALESCE(SUM(total), 0) AS total FROM v_muestras
                   WHERE usuario_id = ? AND creado_en >= ?""", (usuario["id"], hoy)),
        mis_analisis=todos("""SELECT a.*, l.codigo AS lote_codigo FROM analisis a LEFT JOIN lotes l ON l.id = a.lote_id
                              WHERE a.usuario_id = ? ORDER BY a.creado_en DESC, a.id DESC LIMIT 10""",
                           (usuario["id"],)),
        activos=todos("""SELECT * FROM v_lotes WHERE packing_id = ?
                         AND estado IN ('recepcionado', 'en_analisis', 'por_aprobar', 'rechazado')
                         ORDER BY CASE estado WHEN 'rechazado' THEN 0 WHEN 'recepcionado' THEN 1 ELSE 2 END,
                                  creado_en DESC LIMIT 12""", (usuario["empresa_id"],)))
