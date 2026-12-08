"""Especialista de RECUPERACIÓN (ruta negativa): recuperar la confianza del huésped insatisfecho."""
from agente_hoteles.especialistas.base import Especialista, ejecutar_especialista
from agente_hoteles.herramientas.politicas import RUTA_RECUPERACION

ESPECIALISTA = Especialista(
    ruta=RUTA_RECUPERACION,
    nombre="Especialista de recuperación",
    objetivo="Recuperar la confianza de un huésped insatisfecho y resolver la causa de su queja.",
    guia_paso_2=("Empieza reconociendo el problema concreto con empatía y sin excusas. Propón una acción de "
                 "recuperación proporcional: puede incluir un descuento para una próxima estadía y/o beneficios "
                 "no monetarios relacionados con el motivo. Indica que un responsable lo contactará."),
)


def ejecutar(texto: str, sentimiento: dict, llm=None, registrar=None) -> dict:
    return ejecutar_especialista(ESPECIALISTA, texto, sentimiento, llm, registrar)
