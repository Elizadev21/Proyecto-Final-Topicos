"""Especialista de ATENCIÓN NEUTRAL (ruta neutra): conocer mejor la experiencia y detectar mejoras."""
from agente_hoteles.especialistas.base import Especialista, ejecutar_especialista
from agente_hoteles.herramientas.politicas import RUTA_ATENCION_NEUTRAL

ESPECIALISTA = Especialista(
    ruta=RUTA_ATENCION_NEUTRAL,
    nombre="Especialista de atención neutral",
    objetivo="Conocer mejor la experiencia del huésped y detectar oportunidades de mejora.",
    guia_paso_2=("Responde de forma informativa y cordial. Haz UNA pregunta de seguimiento sobre el motivo "
                 "identificado. NO ofrezcas descuentos, reembolsos ni compensaciones económicas."),
)


def ejecutar(texto: str, sentimiento: dict, llm=None, registrar=None) -> dict:
    return ejecutar_especialista(ESPECIALISTA, texto, sentimiento, llm, registrar)
