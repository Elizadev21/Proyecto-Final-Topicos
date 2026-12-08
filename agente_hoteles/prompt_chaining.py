"""
agente_hoteles/prompt_chaining.py
=================================
PATRÓN 3 — PROMPT CHAINING 

Dos llamadas SECUENCIALES al LLM; la salida de la primera es la entrada de la segunda:

    reseña ──► paso_1_extraer_motivo ──► motivo (JSON) ──┐
                                                         ▼
    sentimiento + confianza + ruta ─────────► paso_2_generar_propuesta ──► propuesta (JSON)

La propuesta resultante NO está autorizada: la valida después `politicas.validar_propuesta`.
"""
import json

from agente_hoteles import config
from agente_hoteles import llm as modulo_llm
from agente_hoteles.herramientas import politicas as pol
from agente_hoteles.llm import LLMError, LLMRespuestaInvalida

CATEGORIAS_MOTIVO = ("limpieza", "atencion", "gastronomia", "descanso", "ubicacion", "instalaciones",
                     "precio", "servicio", "otro")
MAX_ASPECTOS = 5


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def _llamar(llm, tarea: str, sistema: str, usuario: str, contexto: dict, reintentos: int = 1) -> dict:
    """Llama al LLM; reintenta solo si respondió con un JSON inválido."""
    ultimo = None
    for _ in range(reintentos + 1):
        try:
            return llm.generar_json(tarea, sistema, usuario, contexto)
        except LLMRespuestaInvalida as exc:
            ultimo = exc
    raise ultimo  # type: ignore[misc]


def _texto_corto(valor, limite: int = 200) -> str:
    return valor.strip()[:limite] if isinstance(valor, str) else ""


# --------------------------------------------------------------------------- #
# PASO 1: extraer el motivo / aspecto principal
# --------------------------------------------------------------------------- #
PROMPT_SISTEMA_PASO_1 = """Eres un analista de experiencia de huéspedes de un hotel.
Lees UNA reseña y extraes el aspecto principal que la motiva. No inventes datos que no estén en el texto.
Responde ÚNICAMENTE con un objeto JSON, sin texto adicional, con esta forma:
{{"categoria": "<una de: {categorias}>",
  "motivo_principal": "<aspecto principal en 2 a 5 palabras>",
  "aspectos": ["<aspecto 1>", "<aspecto 2>"],
  "resumen": "<una frase>"}}
Ejemplos: "habitación sucia" -> categoria "limpieza"; "desayuno delicioso" -> "gastronomia";
"personal descortés" -> "atencion"; "mucho ruido" -> "descanso"."""


def paso_1_extraer_motivo(texto: str, especialista=None, llm=None) -> dict:
    """El LLM identifica el aspecto principal de la reseña. Devuelve un dict validado."""
    llm = llm or modulo_llm.obtener_llm()
    sistema = PROMPT_SISTEMA_PASO_1.format(categorias=", ".join(CATEGORIAS_MOTIVO))
    ruta = getattr(especialista, "ruta", "")
    usuario = (f"Ruta de análisis: {ruta or 'general'}.\n" if ruta else "") + f"Reseña del huésped:\n\"\"\"\n{texto}\n\"\"\""
    bruto = _llamar(llm, "extraer_motivo", sistema, usuario, {"texto": texto})

    categoria = bruto.get("categoria")
    categoria = categoria if categoria in CATEGORIAS_MOTIVO else "otro"
    principal = _texto_corto(bruto.get("motivo_principal"), 80)
    aspectos = bruto.get("aspectos")
    aspectos = [_texto_corto(a, 80) for a in aspectos if isinstance(a, str) and a.strip()][:MAX_ASPECTOS] \
        if isinstance(aspectos, list) else []
    if not principal:
        if not aspectos:
            raise LLMRespuestaInvalida("El LLM no identificó ningún motivo en la reseña.")
        principal = aspectos[0]
    if not aspectos:
        aspectos = [principal]
    return {"categoria": categoria, "motivo_principal": principal, "aspectos": aspectos,
            "resumen": _texto_corto(bruto.get("resumen"), 300)}


# --------------------------------------------------------------------------- #
# PASO 2: generar la propuesta usando el motivo del paso 1
# --------------------------------------------------------------------------- #
PROMPT_SISTEMA_PASO_2 = """Eres el asistente de compensaciones y fidelización de un hotel.
Redactas una PROPUESTA comercial; no apruebas nada: una persona autorizada decide después.

Objetivo de esta ruta ({ruta}): {objetivo}
{guia}

REGLAS OBLIGATORIAS:
- Descuento máximo: {max_desc}%. {regla_descuento}
- Prohibido ofrecer reembolsos totales, noches/estadías gratis o cualquier beneficio fuera de la lista.
- Solo puedes usar estos beneficios no monetarios (campo "codigo"):
{catalogo}
- El mensaje debe presentar todo como SUJETO a las políticas del hotel y a la autorización del equipo.
  Nunca digas que algo ya fue aplicado. Si mencionas un porcentaje, debe coincidir con un beneficio propuesto.
- Tono cordial, personalizado con el motivo identificado, máximo 80 palabras.

Responde ÚNICAMENTE con un objeto JSON, sin texto adicional:
{{"beneficios": [{{"tipo": "descuento", "porcentaje": <numero>}} | {{"tipo": "beneficio", "codigo": "<codigo>"}}],
  "mensaje_al_huesped": "<texto>",
  "pregunta_seguimiento": "<pregunta o null>",
  "justificacion": "<una frase para el equipo interno>"}}"""


def construir_prompt_paso_2(sentimiento: str, motivo: dict, confianza, especialista,
                            correcciones: list[str] | None = None) -> tuple[str, str]:
    catalogo = "\n".join(f"    - {codigo}: {datos['descripcion']}"
                         for codigo, datos in pol.CATALOGO_BENEFICIOS.items()
                         if especialista.ruta in datos["rutas"])
    permite = pol.RUTAS_CON_DESCUENTO.get(especialista.ruta, False)
    regla = ("En esta ruta puedes proponer UN descuento." if permite
             else "En esta ruta NO puedes ofrecer descuentos ni compensaciones económicas.")
    sistema = PROMPT_SISTEMA_PASO_2.format(
        ruta=especialista.ruta, objetivo=especialista.objetivo, guia=especialista.guia_paso_2,
        max_desc=config.DESCUENTO_MAXIMO, regla_descuento=regla, catalogo=catalogo)
    usuario = ("Datos de entrada (el motivo viene del paso 1):\n"
               + json.dumps({"sentimiento": sentimiento, "confianza": confianza, "motivo_identificado": motivo},
                            ensure_ascii=False, indent=2))
    if correcciones:
        usuario += ("\n\nTU PROPUESTA ANTERIOR FUE RECHAZADA por incumplir las reglas:\n- "
                    + "\n- ".join(correcciones) + "\nGenera una propuesta NUEVA que las cumpla.")
    return sistema, usuario


def paso_2_generar_propuesta(sentimiento: str, motivo: dict, confianza, especialista, llm=None,
                             correcciones: list[str] | None = None) -> dict:
    """El LLM genera la propuesta a partir del sentimiento y del motivo del paso 1.
    `correcciones` (opcional) son los motivos por los que una propuesta anterior fue rechazada."""
    llm = llm or modulo_llm.obtener_llm()
    sistema, usuario = construir_prompt_paso_2(sentimiento, motivo, confianza, especialista, correcciones)
    contexto = {"ruta": especialista.ruta, "sentimiento": sentimiento, "motivo": motivo, "confianza": confianza,
                "correcciones": correcciones or []}
    return _llamar(llm, "generar_propuesta", sistema, usuario, contexto)


def ejecutar_cadena(texto: str, sentimiento: dict, especialista, llm=None, registrar=None) -> dict:
    """
    Ejecuta los dos pasos encadenados y registra ambos resultados.
    Devuelve {"motivo": ..., "propuesta": ...}. Lanza LLMError si el LLM falla.
    """
    registrar = registrar or (lambda *a, **k: None)
    llm = llm or modulo_llm.obtener_llm()

    motivo = paso_1_extraer_motivo(texto, especialista, llm)
    registrar("prompt_chain_paso_1", ruta=especialista.ruta, llm=getattr(llm, "nombre", "?"), motivo=motivo)

    propuesta = paso_2_generar_propuesta(sentimiento["etiqueta"], motivo, sentimiento.get("confianza"),
                                         especialista, llm)   # <- la salida del paso 1 entra aquí
    registrar("prompt_chain_paso_2", ruta=especialista.ruta, llm=getattr(llm, "nombre", "?"),
              entrada_motivo=motivo.get("motivo_principal"), propuesta_bruta=propuesta)
    return {"motivo": motivo, "propuesta": propuesta}
