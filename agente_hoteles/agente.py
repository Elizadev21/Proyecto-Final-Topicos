import json
import threading
import time
import uuid
from datetime import datetime, timezone

from agente_hoteles import config, decision
from agente_hoteles import llm as modulo_llm
from agente_hoteles.especialistas import atencion_neutral, fidelizacion, recuperacion
from agente_hoteles.herramientas import politicas
from agente_hoteles.llm import LLMError
from agente_hoteles.modelo_sentimiento import ETIQUETA_DESCONOCIDA, ModeloNoDisponible, predecir_sentimiento

# Estados finales de una ejecución
COMPLETADO = "completado"                     # propuesta válida, pendiente de aprobación humana
ENTRADA_RECHAZADA = "entrada_rechazada"       # no pasó la validación no se ejecutó el modelo
FUERA_DE_ALCANCE = "fuera_de_alcance"         # el LLM decidió que no es una reseña: se responde sin analizar
PIDE_INFORMACION = "pide_informacion"         # el LLM decidió pedir datos al usuario (solicitud incompleta)
REVISION_HUMANA = "revision_humana"           # confianza baja o sentimiento desconocido
PROPUESTA_RECHAZADA = "propuesta_rechazada"   # el LLM propuso algo que incumple las políticas
ERROR_PREDICCION = "error_servicio_prediccion"
ERROR_LLM = "error_servicio_llm"
ERROR_INTERNO = "error_interno"

RUTA_REVISION_HUMANA = "revision_humana"

# Router: etiqueta del modelo -> especialista
ESPECIALISTAS = {"negativo": recuperacion, "positivo": fidelizacion, "neutro": atencion_neutral}

# Registro de herramientas disponibles para el agente (Tool Use)
HERRAMIENTAS = {"predecir_sentimiento": predecir_sentimiento}

_BLOQUEO_LOG = threading.Lock()


# --------------------------------------------------------------------------- #
# ETAPA 4 — Registro de eventos (logs/ejecucion.jsonl)
# --------------------------------------------------------------------------- #
def registrar_evento(evento: dict) -> None:
    """Agrega UNA línea JSON al archivo de registro. Un fallo al escribir nunca rompe al agente."""
    registro = {"fecha": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **evento}
    try:
        ruta = config.ruta_log()
        ruta.parent.mkdir(parents=True, exist_ok=True)
        linea = json.dumps(registro, ensure_ascii=False, default=str)
        with _BLOQUEO_LOG:
            with open(ruta, "a", encoding="utf-8") as f:
                f.write(linea + "\n")
    except OSError as exc:  # pragma: no cover - depende del sistema de archivos
        print(f"[agente] No se pudo escribir el registro: {exc}")


def leer_registros(limite: int = 20) -> list[dict]:
    """Devuelve los últimos `limite` eventos del registro (más recientes al final)."""
    ruta = config.ruta_log()
    if not ruta.exists():
        return []
    registros = []
    with open(ruta, encoding="utf-8") as f:
        lineas = f.readlines()[-max(1, min(limite, 500)):]
    for linea in lineas:
        try:
            registros.append(json.loads(linea))
        except ValueError:
            continue
    return registros


# --------------------------------------------------------------------------- #
# ETAPA 4 — Validación de la entrada
# --------------------------------------------------------------------------- #
def validar_resena(texto) -> dict:
    """
    Valida tipo, longitud y contenido. No ejecuta el modelo.
    Devuelve {"valida": bool, "motivo": str|None, "texto": str|None, "longitud": int}.
    """
    def rechazo(motivo: str, longitud: int = 0) -> dict:
        return {"valida": False, "motivo": motivo, "texto": None, "longitud": longitud}

    if not isinstance(texto, str):
        return rechazo("La entrada debe ser texto.")
    limpio = texto.strip()
    if not limpio:
        return rechazo("La reseña está vacía o contiene solo espacios.")
    n = len(limpio)
    if n < config.LONGITUD_MINIMA:
        return rechazo(f"La reseña es demasiado corta ({n} caracteres; el mínimo es {config.LONGITUD_MINIMA}). "
                       "Escribe más detalles.", n)
    if n > config.LONGITUD_MAXIMA:
        return rechazo(f"La reseña es demasiado larga ({n} caracteres; el máximo es {config.LONGITUD_MAXIMA:,}). "
                       "Acórtala e inténtalo de nuevo.".replace(",", "."), n)
    if not any(c.isalpha() for c in limpio):
        return rechazo("La reseña no contiene letras; escribe una opinión con palabras.", n)
    return {"valida": True, "motivo": None, "texto": limpio, "longitud": n}


# --------------------------------------------------------------------------- #
# Contexto de una ejecución (correlaciona los eventos con un id)
# --------------------------------------------------------------------------- #
class _Ejecucion:
    def __init__(self):
        self.id = uuid.uuid4().hex[:12]
        self.inicio = time.perf_counter()
        self.herramientas: list[dict] = []
        self.decisiones: list[dict] = []
        self.errores: list[str] = []

    def decision(self, fase: str, d: dict) -> None:
        """Guarda y registra una decisión del LLM (con la corrección de las reglas, si hubo)."""
        resumen = {"fase": fase, "intencion": d.get("intencion"), "accion": d["accion"],
                   "accion_llm": d.get("accion_llm"), "corregida": bool(d.get("corregida")),
                   "razon": d.get("razon", "")}
        self.decisiones.append(resumen)
        self.evento("decision_llm", **resumen)

    def evento(self, tipo: str, **datos) -> None:
        registrar_evento({"id_ejecucion": self.id, "evento": tipo, **datos})

    def error(self, etapa: str, exc: Exception | str) -> None:
        mensaje = f"{type(exc).__name__}: {exc}" if isinstance(exc, Exception) else str(exc)
        self.errores.append(f"[{etapa}] {mensaje}")
        self.evento("error", etapa=etapa, error=mensaje)

    def ms(self) -> int:
        return int((time.perf_counter() - self.inicio) * 1000)


class LimiteHerramientas(RuntimeError):
    """Se superó el número máximo de llamadas a herramientas permitido en una ejecución."""


def usar_herramienta(ej: _Ejecucion, nombre: str, **argumentos):
    """TOOL USE: ejecuta una herramienta registrada, midiendo y registrando la llamada.
    Solo se pueden ejecutar herramientas registradas y hasta `MAX_LLAMADAS_HERRAMIENTAS` veces."""
    if nombre not in HERRAMIENTAS:
        raise LimiteHerramientas(f"La herramienta '{nombre}' no está permitida.")
    if len(ej.herramientas) >= config.MAX_LLAMADAS_HERRAMIENTAS:
        raise LimiteHerramientas(
            f"Se alcanzó el máximo de {config.MAX_LLAMADAS_HERRAMIENTAS} llamadas a herramientas.")
    herramienta = HERRAMIENTAS[nombre]
    t0 = time.perf_counter()
    try:
        resultado = herramienta(**argumentos)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        ej.herramientas.append({"nombre": nombre, "ok": False, "duracion_ms": ms})
        ej.evento("herramienta", herramienta=nombre, ok=False, duracion_ms=ms, error=f"{type(exc).__name__}: {exc}")
        raise
    ms = int((time.perf_counter() - t0) * 1000)
    ej.herramientas.append({"nombre": nombre, "ok": True, "duracion_ms": ms})
    ej.evento("herramienta", herramienta=nombre, ok=True, duracion_ms=ms, resultado=resultado)
    return resultado


# --------------------------------------------------------------------------- #
# Construcción de la respuesta
# --------------------------------------------------------------------------- #
def _respuesta(ej: _Ejecucion, estado: str, mensaje: str, *, entrada=None, sentimiento=None, umbral=None,
               ruta=None, especialista=None, motivo=None, propuesta=None, propuesta_bloqueada=None,
               validacion=None, revision=False, llm_nombre=None, pregunta=None) -> dict:
    validacion = validacion or {}
    resp = {
        "id_ejecucion": ej.id,
        "estado": estado,
        "mensaje": mensaje,
        "pregunta": pregunta,
        "decisiones": ej.decisiones,
        "entrada": entrada or {"valida": None, "motivo_rechazo": None, "longitud": None},
        "sentimiento": sentimiento,
        "umbral_confianza": umbral,
        "ruta": ruta,
        "especialista": especialista,
        "motivo": motivo,
        "propuesta": propuesta,
        "propuesta_bloqueada": propuesta_bloqueada,
        "politicas": {
            "descuento_maximo": config.DESCUENTO_MAXIMO,
            "propuesta_valida": validacion.get("valida"),
            "violaciones": validacion.get("violaciones", []),
            "requiere_aprobacion_humana": validacion.get("requiere_aprobacion_humana", False),
            "nivel_aprobacion": validacion.get("nivel_aprobacion"),
        },
        "requiere_revision_humana": revision,
        "herramientas_ejecutadas": ej.herramientas,
        "llm": llm_nombre,
        "errores": ej.errores,
        "duracion_ms": ej.ms(),
    }
    ej.evento("resultado", estado=estado, ruta=ruta, requiere_revision_humana=revision,
              errores=ej.errores, duracion_ms=resp["duracion_ms"])
    return resp


# --------------------------------------------------------------------------- #
# ETAPA 5 — Router
# --------------------------------------------------------------------------- #
def enrutar_y_ejecutar(texto, llm=None, umbral: float | None = None) -> dict:
    """
    Punto de entrada del agente. Recibe una reseña y devuelve el análisis y la propuesta.
    No lanza excepciones: cualquier problema se refleja en `estado` y `errores`.

    `llm` y `umbral` permiten inyectar un LLM distinto o cambiar el umbral (útil en pruebas).
    """
    ej = _Ejecucion()
    try:
        return _ejecutar(ej, texto, llm, umbral)
    except Exception as exc:  # red de seguridad: el agente nunca debe caerse
        ej.error("interno", exc)
        return _respuesta(ej, ERROR_INTERNO,
                          "Ocurrió un error inesperado en el agente. Se registró para su revisión.",
                          revision=True)


def _ejecutar(ej: _Ejecucion, texto, llm, umbral) -> dict:
    umbral = config.umbral_confianza() if umbral is None else umbral
    ej.evento("inicio", longitud_entrada=len(texto) if isinstance(texto, str) else None,
              tipo_entrada=type(texto).__name__,
              entrada=texto[:300] if isinstance(texto, str) else None, umbral_confianza=umbral)

    # 1) Validar tipo, longitud y contenido (sin ejecutar el modelo ni el LLM si falla)
    v = validar_resena(texto)
    ej.evento("validacion_entrada", valida=v["valida"], motivo=v["motivo"], longitud=v["longitud"])
    entrada = {"valida": v["valida"], "motivo_rechazo": v["motivo"], "longitud": v["longitud"]}
    if not v["valida"]:
        return _respuesta(ej, ENTRADA_RECHAZADA, v["motivo"], entrada=entrada, umbral=umbral)
    resena = v["texto"]

    mensaje_error_llm = ("El servicio de generación (LLM) no está disponible o respondió de forma inválida. "
                         "No se generó ninguna propuesta; se deriva a revisión humana.")

    # 2) DECISIÓN DEL LLM según la SOLICITUD: ¿analizar, pedir datos o responder?
    try:
        llm = llm or modulo_llm.obtener_llm()
        d1 = decision.decidir_intencion(resena, llm)
    except LLMError as exc:
        ej.error("llm", exc)
        return _respuesta(ej, ERROR_LLM, mensaje_error_llm, entrada=entrada, umbral=umbral, revision=True,
                          llm_nombre=getattr(llm, "nombre", None))
    nombre_llm = getattr(llm, "nombre", None)
    ej.decision("entrada", d1)
    if d1["intencion"] == "fuera_de_alcance":
        return _respuesta(ej, FUERA_DE_ALCANCE, d1["mensaje_al_usuario"], entrada=entrada, umbral=umbral,
                          llm_nombre=nombre_llm)
    if d1["intencion"] == "falta_informacion":
        return _respuesta(ej, PIDE_INFORMACION, d1["mensaje_al_usuario"], entrada=entrada, umbral=umbral,
                          pregunta=d1["mensaje_al_usuario"], llm_nombre=nombre_llm)

    # 3) TOOL USE: clasificar con el modelo ML
    try:
        sentimiento = usar_herramienta(ej, "predecir_sentimiento", texto=resena)
        etiqueta = sentimiento["etiqueta"]
    except (ModeloNoDisponible, TypeError, KeyError, AttributeError) as exc:
        ej.error("predecir_sentimiento", exc)
        return _respuesta(ej, ERROR_PREDICCION,
                          "El servicio de predicción de sentimiento no está disponible en este momento. "
                          "No se generó ninguna propuesta; inténtalo de nuevo o deriva el caso a una persona.",
                          entrada=entrada, umbral=umbral, revision=True, llm_nombre=nombre_llm)
    except Exception as exc:
        ej.error("predecir_sentimiento", exc)
        return _respuesta(ej, ERROR_PREDICCION,
                          "Falló la ejecución del modelo de sentimiento. No se generó ninguna propuesta.",
                          entrada=entrada, umbral=umbral, revision=True, llm_nombre=nombre_llm)
    confianza = sentimiento.get("confianza")

    # 4) DECISIÓN DEL LLM según el RESULTADO DE LA HERRAMIENTA, acotada por las reglas del agente
    try:
        d2 = decision.decidir_accion(resena, sentimiento, umbral, llm)
    except LLMError as exc:
        ej.error("llm", exc)
        return _respuesta(ej, ERROR_LLM, mensaje_error_llm, entrada=entrada, sentimiento=sentimiento,
                          umbral=umbral, revision=True, llm_nombre=nombre_llm)
    d2 = decision.acotar_accion(d2, sentimiento, umbral)
    ej.decision("resultado_herramienta", d2)
    ej.evento("decision_confianza", etiqueta=etiqueta, confianza=confianza, umbral=umbral,
              suficiente=d2["umbral_ok"], motivo=d2["motivo_regla"])

    if d2["accion"] == "pedir_datos":
        pregunta = d2["mensaje_al_usuario"] or ("¿Podrías contarnos con más detalle qué fue lo que más te gustó "
                                                "o te molestó de tu estadía?")
        if not d2["umbral_ok"]:     # sentimiento desconocido o confianza baja -> persona
            if etiqueta == ETIQUETA_DESCONOCIDA or etiqueta not in ESPECIALISTAS or confianza is None:
                msg = ("No se pudo determinar el sentimiento de la reseña (el modelo no reconoce suficientes "
                       "palabras). Solicita más información al huésped o deriva el caso a una persona.")
            else:
                msg = (f"La confianza del modelo ({confianza:.1%}) es inferior al umbral configurado "
                       f"({umbral:.1%}). No se activa ninguna compensación ni promoción automática: "
                       "se requiere revisión humana o más información del huésped.")
            return _respuesta(ej, REVISION_HUMANA, msg, entrada=entrada, sentimiento=sentimiento, umbral=umbral,
                              ruta=RUTA_REVISION_HUMANA, revision=True, pregunta=pregunta, llm_nombre=nombre_llm)
        return _respuesta(ej, PIDE_INFORMACION, pregunta, entrada=entrada, sentimiento=sentimiento,
                          umbral=umbral, pregunta=pregunta, llm_nombre=nombre_llm)

    # 5) ROUTER: elegir especialista según la etiqueta
    modulo = ESPECIALISTAS[etiqueta]
    especialista = modulo.ESPECIALISTA
    ej.evento("ruta_seleccionada", etiqueta=etiqueta, ruta=especialista.ruta, especialista=especialista.nombre,
              accion=d2["accion"])

    # 6) Especialista: PROMPT CHAINING + validación de políticas
    try:
        resultado = modulo.ejecutar(resena, sentimiento, llm, ej.evento)
    except LLMError as exc:
        ej.error("llm", exc)
        return _respuesta(ej, ERROR_LLM, mensaje_error_llm, entrada=entrada, sentimiento=sentimiento,
                          umbral=umbral, ruta=especialista.ruta, especialista=especialista.nombre,
                          revision=True, llm_nombre=nombre_llm)
    validacion = resultado["validacion"]

    # 7) ¿La propuesta respeta las políticas?
    if not validacion["valida"]:
        return _respuesta(ej, PROPUESTA_RECHAZADA,
                          "La propuesta generada incumple las políticas comerciales del hotel y fue bloqueada. "
                          "Se requiere revisión humana: " + " ".join(validacion["violaciones"]),
                          entrada=entrada, sentimiento=sentimiento, umbral=umbral, ruta=especialista.ruta,
                          especialista=especialista.nombre, motivo=resultado["motivo"],
                          propuesta_bloqueada=resultado["propuesta_bruta"], validacion=validacion,
                          revision=True, llm_nombre=nombre_llm)

    propuesta = validacion["propuesta"]
    if validacion["requiere_aprobacion_humana"]:
        mensaje = ("Propuesta generada y validada. Ningún beneficio se ha aplicado: queda pendiente de la "
                   f"autorización de {validacion['nivel_aprobacion']}.")
    else:
        mensaje = "Respuesta generada y validada. No incluye beneficios ni descuentos."
    return _respuesta(ej, COMPLETADO, mensaje, entrada=entrada, sentimiento=sentimiento, umbral=umbral,
                      ruta=especialista.ruta, especialista=especialista.nombre, motivo=resultado["motivo"],
                      propuesta=propuesta, validacion=validacion,
                      revision=validacion["requiere_aprobacion_humana"], llm_nombre=nombre_llm)


if __name__ == "__main__":
    import sys
    entrada_cli = " ".join(sys.argv[1:]) or "La atención fue excelente y el desayuno delicioso"
    print(json.dumps(enrutar_y_ejecutar(entrada_cli), ensure_ascii=False, indent=2))
