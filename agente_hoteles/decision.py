"""
agente_hoteles/decision.py
==========================
DECISIÓN DEL LLM durante la ejecución

El modelo de lenguaje decide en DOS momentos si corresponde PEDIR DATOS, RESPONDER o PROPONER:

  1) decidir_intencion  (según la SOLICITUD, antes de usar herramientas)
       resena             -> accion "analizar": se ejecuta la herramienta de sentimiento
       falta_informacion  -> accion "pedir_datos": se pregunta al usuario
       fuera_de_alcance   -> accion "responder": se explica el alcance del agente
  2) decidir_accion     (según el RESULTADO DE LA HERRAMIENTA)
       proponer   -> reseña negativa/positiva con confianza suficiente: compensación o fidelización
       responder  -> reseña neutra: respuesta informativa, sin compensaciones
       pedir_datos-> confianza insuficiente: se pide más contexto
"""
import json
import unicodedata

from agente_hoteles import llm as modulo_llm
from agente_hoteles.llm import LLMError, LLMRespuestaInvalida

INTENCIONES = ("resena", "falta_informacion", "fuera_de_alcance")
ACCION_POR_INTENCION = {"resena": "analizar", "falta_informacion": "pedir_datos", "fuera_de_alcance": "responder"}
ACCIONES_TRAS_HERRAMIENTA = ("proponer", "responder", "pedir_datos")
ACCION_POR_ETIQUETA = {"negativo": "proponer", "positivo": "proponer", "neutro": "responder"}

#Filtro de entrada 
PROMPT_INTENCION = """Eres el filtro de entrada de un agente de hotel. El agente SOLO sirve para analizar reseñas
de huéspedes sobre su estadía y proponer una respuesta o compensación. No hace reservas, no responde preguntas
generales ni hace otras tareas.

Clasifica el mensaje del usuario en UNA intención:
- "resena": es una opinión o queja sobre la estadía (habitación, atención, limpieza, comida, ruido, ubicación...).
- "falta_informacion": parece una opinión pero es demasiado vaga para analizarla (p. ej. "fue horrible"):
  falta saber a qué se refiere.
- "fuera_de_alcance": no es una reseña (preguntas generales, reservas, otras tareas).

Elige también la acción: "analizar" para resena, "pedir_datos" para falta_informacion, "responder" para
fuera_de_alcance. Para pedir_datos o responder escribe en "mensaje_al_usuario" una frase breve, cordial y en español
(una pregunta concreta si pides datos; si respondes, explica el alcance del agente).

Responde ÚNICAMENTE con JSON, sin texto adicional:
{"intencion": "resena|falta_informacion|fuera_de_alcance", "accion": "analizar|pedir_datos|responder",
 "razon": "<una frase>", "mensaje_al_usuario": "<texto o null>"}"""

PROMPT_ACCION = """Eres el decisor de un agente de compensaciones y fidelización de un hotel.
Ya se clasificó la reseña con un modelo de aprendizaje automático. Decide la siguiente acción:
- "proponer": reseña negativa o positiva con confianza suficiente -> se propondrá una compensación o un incentivo.
- "responder": reseña neutra -> se redactará una respuesta informativa SIN descuentos.
- "pedir_datos": la confianza es menor al umbral o el resultado es dudoso -> se pedirá más contexto al huésped.
Regla: si la confianza es menor al umbral, la acción debe ser "pedir_datos".
Si eliges pedir_datos, escribe en "mensaje_al_usuario" UNA pregunta concreta en español.

Responde ÚNICAMENTE con JSON, sin texto adicional:
{"accion": "proponer|responder|pedir_datos", "razon": "<una frase>", "mensaje_al_usuario": "<texto o null>"}"""


def _norm(valor):  #normaliza valores especificos
    """'Reseña' -> 'resena', 'falta información' -> 'falta_informacion' (los modelos pequeños varían el formato)."""
    if not isinstance(valor, str):
        return valor
    t = unicodedata.normalize("NFD", valor.strip().lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return t.replace(" ", "_").replace("-", "_")


def _texto(valor, limite: int = 400) -> str | None:   #Esta función valida y limpia el texto que recibe, elimina espacios innecesario
    return valor.strip()[:limite] if isinstance(valor, str) and valor.strip() else None


def _llamar(llm, tarea, sistema, usuario, contexto):
    ultimo = None
    for _ in range(2):                       # un reintento solo si el JSON es inválido
        try:
            return llm.generar_json(tarea, sistema, usuario, contexto)
        except LLMRespuestaInvalida as exc:
            ultimo = exc
    raise ultimo 


def decidir_intencion(texto: str, llm=None) -> dict:
    """Fase 1. Devuelve {"intencion", "accion", "razon", "mensaje_al_usuario", "corregida": bool}."""
    llm = llm or modulo_llm.obtener_llm()
    usuario = f"Mensaje del usuario:\n\"\"\"\n{texto}\n\"\"\""
    bruto = _llamar(llm, "decidir_intencion", PROMPT_INTENCION, usuario, {"texto": texto})
    intencion = _norm(bruto.get("intencion"))
    if intencion not in INTENCIONES:
        raise LLMRespuestaInvalida(f"Intención inválida del LLM: {intencion!r}")
    esperada = ACCION_POR_INTENCION[intencion]
    accion = _norm(bruto.get("accion"))
    corregida = accion != esperada            # el código mantiene la coherencia intención <-> acción
    mensaje = _texto(bruto.get("mensaje_al_usuario"))
    if intencion != "resena" and not mensaje:
        mensaje = ("Cuéntanos con más detalle qué te pareció tu estadía." if intencion == "falta_informacion"
                   else "Solo puedo analizar reseñas de huéspedes sobre su estadía en el hotel.")
    return {"intencion": intencion, "accion": esperada, "razon": _texto(bruto.get("razon")) or "",
            "mensaje_al_usuario": mensaje, "corregida": corregida, "accion_llm": accion}


def decidir_accion(texto: str, sentimiento: dict, umbral: float, llm=None) -> dict:
    """Fase 2. El LLM decide con el resultado de la herramienta. Devuelve {"accion", "razon", "mensaje_al_usuario"}."""
    llm = llm or modulo_llm.obtener_llm()
    datos = {"sentimiento": sentimiento.get("etiqueta"), "confianza": sentimiento.get("confianza"),
             "umbral_confianza": umbral}
    usuario = (f"Reseña:\n\"\"\"\n{texto}\n\"\"\"\nResultado de la herramienta de sentimiento:\n"
               + json.dumps(datos, ensure_ascii=False))
    contexto = {"etiqueta": datos["sentimiento"], "confianza": datos["confianza"], "umbral": umbral, "texto": texto}
    bruto = _llamar(llm, "decidir_accion", PROMPT_ACCION, usuario, contexto)
    accion = _norm(bruto.get("accion"))
    if accion not in ACCIONES_TRAS_HERRAMIENTA:
        raise LLMRespuestaInvalida(f"Acción inválida del LLM: {accion!r}")
    return {"accion": accion, "razon": _texto(bruto.get("razon")) or "",
            "mensaje_al_usuario": _texto(bruto.get("mensaje_al_usuario"))}


def acotar_accion(decision: dict, sentimiento: dict, umbral: float) -> dict:
    """
    El código acota lo que el LLM puede elegir:
      - sentimiento desconocido, etiqueta inesperada o confianza < umbral  -> solo "pedir_datos".
      - con confianza suficiente: la acción propia de la etiqueta (negativo/positivo -> proponer,
        neutro -> responder) o "pedir_datos" si el LLM le falta contexto.
    """
    etiqueta, confianza = sentimiento.get("etiqueta"), sentimiento.get("confianza")
    utilizable = etiqueta in ACCION_POR_ETIQUETA and confianza is not None
    if not utilizable or confianza < umbral:
        permitida = {"pedir_datos"}
        motivo = "sentimiento desconocido" if not utilizable else "confianza inferior al umbral"
    else:
        permitida = {ACCION_POR_ETIQUETA[etiqueta], "pedir_datos"}
        motivo = "acción propia de la etiqueta"
    final = dict(decision)
    final["accion_llm"] = decision["accion"]
    final["corregida"] = decision["accion"] not in permitida
    if final["corregida"]:
        final["accion"] = ACCION_POR_ETIQUETA[etiqueta] if (utilizable and confianza >= umbral) else "pedir_datos"
        final["razon"] = (f"Corregida por las reglas del agente ({motivo}). " + decision.get("razon", "")).strip()
    final["motivo_regla"] = motivo
    final["umbral_ok"] = bool(utilizable and confianza >= umbral)
    return final


__all__ = ["decidir_intencion", "decidir_accion", "acotar_accion", "LLMError"]
