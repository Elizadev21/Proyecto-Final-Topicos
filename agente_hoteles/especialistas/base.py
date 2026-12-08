"""
agente_hoteles/especialistas/base.py
====================================
Definición común de un especialista del Router y su ejecución:
  Prompt Chaining ->  validación con políticas
"""
from dataclasses import dataclass
from typing import Callable

from agente_hoteles import config, prompt_chaining
from agente_hoteles.herramientas import politicas


@dataclass(frozen=True)
class Especialista:
    ruta: str            # recuperacion | fidelizacion | atencion_neutral
    nombre: str
    objetivo: str
    guia_paso_2: str     # instrucciones propias de la ruta para el segundo prompt


def ejecutar_especialista(especialista: Especialista, texto: str, sentimiento: dict, llm=None,
                          registrar: Callable | None = None) -> dict:
    """
    Devuelve {"motivo": dict, "propuesta_bruta": dict, "validacion": dict}.
    `validacion["valida"]` es False si la propuesta incumple las políticas.
    Lanza LLMError si el LLM falla (lo trata el agente).
    """
    registrar = registrar or (lambda *a, **k: None)
    resultado = prompt_chaining.ejecutar_cadena(texto, sentimiento, especialista, llm, registrar)
    propuesta, intento = resultado["propuesta"], 1
    while True:
        validacion = politicas.validar_propuesta(propuesta, especialista.ruta)
        registrar("validacion_politicas", ruta=especialista.ruta, intento=intento, valida=validacion["valida"],
                  violaciones=validacion["violaciones"],
                  requiere_aprobacion_humana=validacion["requiere_aprobacion_humana"],
                  nivel_aprobacion=validacion["nivel_aprobacion"])
        if validacion["valida"] or intento > config.REINTENTOS_PROPUESTA:
            break
        # Una sola oportunidad de corrección: se le dicen al LLM las reglas que incumplió.
        intento += 1
        registrar("reintento_propuesta", ruta=especialista.ruta, intento=intento,
                  motivos=validacion["violaciones"])
        propuesta = prompt_chaining.paso_2_generar_propuesta(
            sentimiento["etiqueta"], resultado["motivo"], sentimiento.get("confianza"), especialista, llm,
            correcciones=validacion["violaciones"])
        registrar("prompt_chain_paso_2", ruta=especialista.ruta, intento=intento,
                  llm=getattr(llm, "nombre", "?"), propuesta_bruta=propuesta)
    return {"motivo": resultado["motivo"], "propuesta_bruta": propuesta, "validacion": validacion,
            "intentos": intento}
