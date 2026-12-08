"""
agente_hoteles/herramientas/politicas.py
========================================
Validación de las propuestas comerciales con CÓDIGO PYTHON 

El LLM solo PROPONE. Nada de lo que escribe se considera autorizado hasta que
`validar_propuesta` lo aprueba, y aun así nunca se aplica solo: todo beneficio
queda "pendiente_de_aprobacion" hasta que lo autorice una persona.

Reglas que se verifican:
  1. Descuento (o reembolso parcial) máximo: 15 %.
  2. Prohibido el reembolso total automático.
  3. Solo se admiten beneficios no monetarios del catálogo del hotel
     (el LLM no puede inventar beneficios).
  4. Cada ruta solo puede ofrecer lo que le corresponde (atención neutral no
     ofrece ningún descuento).
  5. El mensaje al huésped no puede prometer más de lo validado: porcentajes
     distintos al aprobado, "reembolso total", "noche gratis" o presentar el
     beneficio como ya aplicado.
"""
import re
from typing import Any

from agente_hoteles import config

RUTA_RECUPERACION = "recuperacion"
RUTA_FIDELIZACION = "fidelizacion"
RUTA_ATENCION_NEUTRAL = "atencion_neutral"
RUTAS_COMERCIALES = (RUTA_RECUPERACION, RUTA_FIDELIZACION, RUTA_ATENCION_NEUTRAL)

# Qué rutas pueden ofrecer una compensación económica (descuento / reembolso parcial)
RUTAS_CON_DESCUENTO = {RUTA_RECUPERACION: True, RUTA_FIDELIZACION: True, RUTA_ATENCION_NEUTRAL: False}

# Catálogo cerrado de beneficios NO monetarios permitidos por el hotel.
# "aprobacion": False marca acciones meramente informativas (encuesta, información, contacto)
# que no comprometen al hotel; todo lo demás requiere autorización de una persona.
CATALOGO_BENEFICIOS: dict[str, dict] = {
    "atencion_prioritaria": {
        "descripcion": "Atención prioritaria del equipo de recepción durante la próxima estadía",
        "rutas": (RUTA_RECUPERACION,)},
    "contacto_gerencia": {
        "descripcion": "Llamada de seguimiento de la gerencia para escuchar y resolver lo ocurrido",
        "rutas": (RUTA_RECUPERACION,)},
    "revision_habitacion": {
        "descripcion": "Revisión de la habitación por el equipo de limpieza antes de la llegada",
        "rutas": (RUTA_RECUPERACION,)},
    "cambio_habitacion": {
        "descripcion": "Cambio de habitación sujeto a disponibilidad",
        "rutas": (RUTA_RECUPERACION,)},
    "late_checkout": {
        "descripcion": "Salida tardía (late check-out) sujeta a disponibilidad",
        "rutas": (RUTA_RECUPERACION, RUTA_FIDELIZACION)},
    "upgrade_habitacion": {
        "descripcion": "Mejora de categoría de habitación sujeta a disponibilidad",
        "rutas": (RUTA_RECUPERACION, RUTA_FIDELIZACION)},
    "desayuno_cortesia": {
        "descripcion": "Desayuno de cortesía durante la próxima estadía",
        "rutas": (RUTA_RECUPERACION, RUTA_FIDELIZACION)},
    "bienvenida_cortesia": {
        "descripcion": "Detalle de bienvenida de cortesía a la llegada",
        "rutas": (RUTA_FIDELIZACION,)},
    "programa_fidelizacion": {
        "descripcion": "Invitación al programa de fidelización del hotel",
        "rutas": (RUTA_FIDELIZACION,)},
    "acceso_ofertas_anticipadas": {
        "descripcion": "Acceso anticipado a las ofertas y temporadas del hotel",
        "rutas": (RUTA_FIDELIZACION,)},
    "encuesta_seguimiento": {
        "descripcion": "Breve encuesta de seguimiento para conocer mejor su experiencia",
        "rutas": RUTAS_COMERCIALES,
        "aprobacion": False},
    "contacto_personalizado": {
        "descripcion": "Contacto personalizado del equipo de atención al huésped",
        "rutas": (RUTA_ATENCION_NEUTRAL,),
        "aprobacion": False},
    "informacion_servicios": {
        "descripcion": "Información sobre los servicios e instalaciones del hotel",
        "rutas": (RUTA_ATENCION_NEUTRAL,),
        "aprobacion": False},
}

TIPOS_MONETARIOS = ("descuento", "reembolso")
MAX_BENEFICIOS = 4

_RE_PORCENTAJE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:%|por\s*ciento)", re.IGNORECASE)
_PATRONES_PROHIBIDOS = [
    (re.compile(r"reembolso\s+(total|completo|integral)|devoluci[oó]n\s+(total|completa|integral|del\s+100)", re.I),
     "el mensaje promete un reembolso total"),
    (re.compile(r"(noche|estad[ií]a|alojamiento|hospedaje)\s+(gratis|gratuit[ao]|sin\s+costo)", re.I),
     "el mensaje promete una estadía gratuita, que no está permitida"),
    (re.compile(r"\b(ya\s+(se\s+)?(aplic|acredit|reembols|descont)\w*|hemos\s+(aplicado|acreditado|reembolsado)|"
                r"se\s+ha\s+(aplicado|acreditado|reembolsado))", re.I),
     "el mensaje presenta el beneficio como ya aplicado (debe estar sujeto a aprobación)"),
]


def es_monetario(beneficio: dict) -> bool:
    return beneficio.get("tipo") in TIPOS_MONETARIOS


def _numero(valor: Any):
    """Devuelve float si `valor` es un número (o un texto numérico como "15" o "15%"); si no, None.
    Los modelos de lenguaje pequeños a veces escriben los números como texto; la validación del
    límite se aplica igual sobre el valor ya convertido."""
    if isinstance(valor, bool):
        return None
    if isinstance(valor, (int, float)):
        return float(valor)
    if isinstance(valor, str):
        m = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*%?\s*", valor)
        if m:
            return float(m.group(1).replace(",", "."))
    return None


def _validar_beneficio(b: Any, ruta: str, violaciones: list[str]) -> dict | None:
    """Valida UN beneficio. Devuelve su versión normalizada o None si es inválido."""
    if not isinstance(b, dict):
        violaciones.append("Un beneficio no tiene el formato esperado.")
        return None
    tipo = b.get("tipo")

    if tipo in TIPOS_MONETARIOS:
        pct = _numero(b.get("porcentaje"))
        nombre = "descuento" if tipo == "descuento" else "reembolso"
        if tipo == "reembolso" and (b.get("total") is True or (pct is not None and pct >= 100)):
            violaciones.append("Los reembolsos totales automáticos están prohibidos.")
            return None
        if pct is None or pct <= 0:
            violaciones.append(f"El {nombre} no indica un porcentaje válido.")
            return None
        if pct > config.DESCUENTO_MAXIMO:
            violaciones.append(
                f"El {nombre} del {pct:g}% supera el máximo autorizado del {config.DESCUENTO_MAXIMO}%.")
            return None
        if not RUTAS_CON_DESCUENTO.get(ruta, False):
            violaciones.append(f"La ruta '{ruta}' no puede ofrecer {nombre}s ni compensaciones económicas.")
            return None
        etiqueta = ("Descuento" if tipo == "descuento" else "Reembolso parcial")
        return {"tipo": tipo, "porcentaje": pct, "monetario": True, "requiere_aprobacion": True,
                "descripcion": f"{etiqueta} del {pct:g}% en una próxima estadía, sujeto a las políticas del hotel"}

    if tipo == "beneficio":
        codigo = b.get("codigo")
        entrada = CATALOGO_BENEFICIOS.get(codigo) if isinstance(codigo, str) else None
        if entrada is None:
            violaciones.append(f"El beneficio '{codigo}' no existe en el catálogo permitido por el hotel.")
            return None
        if ruta not in entrada["rutas"]:
            violaciones.append(f"El beneficio '{codigo}' no está permitido en la ruta '{ruta}'.")
            return None
        return {"tipo": "beneficio", "codigo": codigo, "monetario": False,
                "requiere_aprobacion": entrada.get("aprobacion", True), "descripcion": entrada["descripcion"]}

    violaciones.append(f"Tipo de beneficio no reconocido: '{tipo}'.")
    return None


def validar_texto_mensaje(textos: list[str], porcentajes_aprobados: list[float]) -> list[str]:
    """Revisa que los textos libres del LLM no prometan más de lo validado."""
    problemas = []
    for texto in textos:
        if not isinstance(texto, str):
            continue
        for patron, descripcion in _PATRONES_PROHIBIDOS:
            if patron.search(texto) and descripcion not in problemas:
                problemas.append(descripcion)
        for m in _RE_PORCENTAJE.finditer(texto):
            valor = float(m.group(1).replace(",", "."))
            if valor > config.DESCUENTO_MAXIMO:
                msg = f"el mensaje menciona un {valor:g}%, que supera el máximo autorizado del {config.DESCUENTO_MAXIMO}%"
            elif valor not in porcentajes_aprobados:
                msg = f"el mensaje menciona un {valor:g}% que no corresponde a ningún beneficio validado"
            else:
                continue
            if msg not in problemas:
                problemas.append(msg)
    return [p[0].upper() + p[1:] + "." for p in problemas]


def validar_propuesta(propuesta: Any, ruta: str) -> dict:
    """
    Valida una propuesta del LLM contra las políticas del hotel.

    Devuelve:
      {"valida": bool,
       "violaciones": [str],            # motivos de rechazo
       "requiere_aprobacion_humana": bool,
       "nivel_aprobacion": None|"recepcion"|"gerencia",
       "propuesta": dict|None}          # versión normalizada (solo si es válida)
    """
    violaciones: list[str] = []
    if ruta not in RUTAS_COMERCIALES:
        return _resultado(False, [f"Ruta desconocida: '{ruta}'."], None, [])
    if not isinstance(propuesta, dict):
        return _resultado(False, ["La propuesta no tiene el formato esperado."], None, [])

    beneficios_brutos = propuesta.get("beneficios", [])
    if beneficios_brutos is None:
        beneficios_brutos = []
    if not isinstance(beneficios_brutos, list):
        return _resultado(False, ["Los beneficios deben ser una lista."], None, [])
    if len(beneficios_brutos) > MAX_BENEFICIOS:
        violaciones.append(f"Se proponen demasiados beneficios (máximo {MAX_BENEFICIOS}).")

    beneficios: list[dict] = []
    for b in beneficios_brutos:
        normalizado = _validar_beneficio(b, ruta, violaciones)
        if normalizado is not None:
            beneficios.append(normalizado)
    if sum(1 for b in beneficios if b["monetario"]) > 1:
        violaciones.append("Solo se permite una compensación económica por propuesta.")

    mensaje = propuesta.get("mensaje_al_huesped")
    if not isinstance(mensaje, str) or not mensaje.strip():
        violaciones.append("La propuesta no incluye un mensaje para el huésped.")
    pregunta = propuesta.get("pregunta_seguimiento")
    justificacion = propuesta.get("justificacion")

    aprobados = [b["porcentaje"] for b in beneficios if b["monetario"]]
    violaciones += validar_texto_mensaje([mensaje, pregunta, justificacion], aprobados)

    if violaciones:
        return _resultado(False, violaciones, None, beneficios)

    normalizada = {
        "beneficios": beneficios,
        "mensaje_al_huesped": mensaje.strip(),
        "pregunta_seguimiento": pregunta.strip() if isinstance(pregunta, str) and pregunta.strip() else None,
        "justificacion": justificacion.strip() if isinstance(justificacion, str) else "",
        "estado": ("pendiente_de_aprobacion" if any(b["requiere_aprobacion"] for b in beneficios)
                   else "informativa"),
        "aplicado": False,   # el agente NUNCA aplica un beneficio por sí mismo
    }
    return _resultado(True, [], normalizada, beneficios)


def _resultado(valida: bool, violaciones: list[str], propuesta: dict | None, beneficios: list[dict]) -> dict:
    requiere = bool(valida and any(b["requiere_aprobacion"] for b in beneficios))
    nivel = None
    if requiere:
        nivel = "gerencia" if any(b["monetario"] for b in beneficios) else "recepcion"
    return {"valida": valida, "violaciones": violaciones, "requiere_aprobacion_humana": requiere,
            "nivel_aprobacion": nivel, "propuesta": propuesta}
