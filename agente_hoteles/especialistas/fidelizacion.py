"""Especialista de FIDELIZACIÓN (ruta positiva): incentivar que el huésped vuelva al hotel."""
from agente_hoteles.especialistas.base import Especialista, ejecutar_especialista
from agente_hoteles.herramientas.politicas import RUTA_FIDELIZACION

ESPECIALISTA = Especialista(
    ruta=RUTA_FIDELIZACION,
    nombre="Especialista de fidelización",
    objetivo="Agradecer al huésped satisfecho e incentivar que vuelva a hospedarse.",
    guia_paso_2=("Agradece mencionando los aspectos positivos concretos. Propón invitarlo al programa de "
                 "fidelización u otros beneficios no monetarios para una próxima estadía. Evita descuentos "
                 "salvo que sea imprescindible."),
)


def ejecutar(texto: str, sentimiento: dict, llm=None, registrar=None) -> dict:
    return ejecutar_especialista(ESPECIALISTA, texto, sentimiento, llm, registrar)
