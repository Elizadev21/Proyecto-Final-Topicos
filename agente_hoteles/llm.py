"""
agente_hoteles/llm.py
=====================
Cliente del modelo de lenguaje (LLM) del agente.

Proveedores (variable LLM_PROVIDER en agente_hoteles/.env):
  - gemini    : Google Gemini mediante API REST. Requiere GEMINI_API_KEY.
  - simulado  : sin LLM real. Respuestas deterministas basadas en reglas. Solo para desarrollar y probar.
Interfaz única:  generar_json(tarea, sistema, usuario, contexto) -> dict
  * `sistema` y `usuario` son los prompts que reciben los proveedores reales.
  * `tarea` y `contexto` solo los usa el proveedor simulado (no tiene un modelo
    que lea el prompt, así que recibe los mismos datos de forma estructurada).
"""
import json
import re
import unicodedata

import httpx

from agente_hoteles import config
from agente_hoteles.herramientas import politicas as pol


class LLMError(RuntimeError):
    """El LLM no respondió o devolvió algo inutilizable."""

class LLMRespuestaInvalida(LLMError):
    """El LLM respondió, pero no con el JSON esperado (se puede reintentar)."""


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def extraer_json(texto: str) -> dict:
    """Obtiene un objeto JSON de la respuesta del LLM (tolera ```json ... ``` y texto extra)."""
    if not isinstance(texto, str) or not texto.strip():
        raise LLMRespuestaInvalida("El LLM devolvió una respuesta vacía.")
    limpio = re.sub(r"^```(?:json)?\s*|\s*```$", "", texto.strip(), flags=re.IGNORECASE)
    try:
        dato = json.loads(limpio)
    except ValueError:
        inicio, fin = limpio.find("{"), limpio.rfind("}")
        if inicio == -1 or fin <= inicio:
            raise LLMRespuestaInvalida("La respuesta del LLM no contiene un objeto JSON.")
        try:
            dato = json.loads(limpio[inicio:fin + 1])
        except ValueError as exc:
            raise LLMRespuestaInvalida(f"JSON inválido en la respuesta del LLM: {exc}") from exc
    if not isinstance(dato, dict):
        raise LLMRespuestaInvalida("El LLM debía devolver un objeto JSON.")
    return dato


# --------------------------------------------------------------------------- #
# Proveedores reales
# --------------------------------------------------------------------------- #
class _ProveedorHTTP:
    nombre = ""

    def _post(self, url: str, cabeceras: dict, cuerpo: dict) -> dict:
        try:
            r = httpx.post(url, headers=cabeceras, json=cuerpo, timeout=config.timeout_llm())
        except httpx.HTTPError as exc:
            raise LLMError(f"No se pudo contactar al servicio LLM ({self.nombre}): {exc}") from exc
        if r.status_code >= 400:
            raise LLMError(f"El servicio LLM ({self.nombre}) respondió HTTP {r.status_code}: {r.text[:200]}")
        try:
            return r.json()
        except ValueError as exc:
            raise LLMError("El servicio LLM devolvió una respuesta que no es JSON.") from exc


class ProveedorGemini(_ProveedorHTTP):
    """Google Gemini mediante la API REST de Generative Language."""

    nombre = "gemini"

    def generar_json(self, tarea, sistema, usuario, contexto) -> dict:
        clave = config.clave_llm()
        if not clave:
            raise LLMError("Falta GEMINI_API_KEY en agente_hoteles/.env.")
        modelo = config.modelo_llm()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent"
        cuerpo = {
            "systemInstruction": {"parts": [{"text": sistema}]},
            "contents": [{"role": "user", "parts": [{"text": usuario}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "maxOutputTokens": 1200,
            },
        }
        datos = self._post(
            url,
            {"x-goog-api-key": clave, "Content-Type": "application/json"},
            cuerpo,
        )
        try:
            partes = datos["candidates"][0]["content"]["parts"]
            texto = "".join(p.get("text", "") for p in partes if isinstance(p, dict))
        except (KeyError, IndexError, TypeError) as exc:
            motivo = datos.get("promptFeedback", {}).get("blockReason") if isinstance(datos, dict) else None
            detalle = f" Motivo de bloqueo: {motivo}." if motivo else ""
            raise LLMError(f"Respuesta inesperada de Gemini.{detalle}") from exc
        return extraer_json(texto)



class ProveedorAnthropic(_ProveedorHTTP):
    nombre = "anthropic"

    def generar_json(self, tarea, sistema, usuario, contexto) -> dict:
        clave = config.clave_llm()
        if not clave:
            raise LLMError("Falta ANTHROPIC_API_KEY en agente_hoteles/.env.")
        datos = self._post(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": clave, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            {"model": config.modelo_llm(), "max_tokens": 800, "temperature": 0.2,
             "system": sistema, "messages": [{"role": "user", "content": usuario}]},
        )
        try:
            texto = "".join(b.get("text", "") for b in datos["content"] if b.get("type") == "text")
        except (KeyError, TypeError, AttributeError) as exc:
            raise LLMError("Respuesta inesperada de Anthropic.") from exc
        return extraer_json(texto)


class ProveedorOpenAI(_ProveedorHTTP):
    nombre = "openai"

    def generar_json(self, tarea, sistema, usuario, contexto) -> dict:
        clave = config.clave_llm()
        if not clave:
            raise LLMError("Falta OPENAI_API_KEY en agente_hoteles/.env.")
        datos = self._post(
            f"{config.url_base_openai()}/chat/completions",
            {"Authorization": f"Bearer {clave}", "Content-Type": "application/json"},
            {"model": config.modelo_llm(), "temperature": 0.2,
             "response_format": {"type": "json_object"},
             "messages": [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}]},
        )
        try:
            texto = datos["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Respuesta inesperada del servicio OpenAI.") from exc
        return extraer_json(texto)


class ProveedorOllama:
    """LLM local con Ollama (https://ollama.com). Usa la API nativa /api/chat con format=json."""

    def __init__(self):
        self.modelo = config.modelo_llm()
        self.host = config.url_ollama()
        self.nombre = f"ollama:{self.modelo}"

    # -- utilidades ---------------------------------------------------------
    def _sin_servidor(self, exc) -> LLMError:
        return LLMError(f"No se pudo conectar con Ollama en {self.host} ({exc}). "
                        "¿Está en ejecución? Abre la aplicación Ollama o ejecuta `ollama serve`.")

    def verificar(self) -> dict:
        """Comprueba que Ollama responde y que el modelo está descargado. No genera texto."""
        try:
            r = httpx.get(f"{self.host}/api/tags", timeout=5.0)
            r.raise_for_status()
            instalados = [m.get("name", "") for m in r.json().get("models", [])]
        except (httpx.HTTPError, ValueError) as exc:
            return {"disponible": False, "detalle": str(self._sin_servidor(exc)), "modelos": []}
        if not any(n == self.modelo or n == f"{self.modelo}:latest" for n in instalados):
            return {"disponible": False, "modelos": instalados,
                    "detalle": f"El modelo '{self.modelo}' no está descargado. Ejecuta: ollama pull {self.modelo}"}
        return {"disponible": True, "detalle": f"Ollama responde en {self.host} y el modelo está instalado.",
                "modelos": instalados}

    # -- generación ---------------------------------------------------------
    def generar_json(self, tarea, sistema, usuario, contexto) -> dict:
        cuerpo = {"model": self.modelo, "stream": False, "format": "json", "keep_alive": "10m",
                  "options": {"temperature": 0.2, "num_predict": 500},
                  "messages": [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}]}
        try:
            r = httpx.post(f"{self.host}/api/chat", json=cuerpo, timeout=config.timeout_llm())
        except httpx.ConnectError as exc:
            raise self._sin_servidor(exc) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama no respondió a tiempo o falló la conexión ({type(exc).__name__}). "
                           "La primera llamada puede tardar mientras carga el modelo; "
                           "sube LLM_TIMEOUT en agente_hoteles/.env si tu equipo es lento.") from exc
        if r.status_code == 404:
            raise LLMError(f"El modelo '{self.modelo}' no está descargado en Ollama. "
                           f"Ejecuta: ollama pull {self.modelo}")
        if r.status_code >= 400:
            raise LLMError(f"Ollama respondió HTTP {r.status_code}: {r.text[:200]}")
        try:
            texto = r.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError("Respuesta inesperada de Ollama.") from exc
        return extraer_json(texto)


# --------------------------------------------------------------------------- #
# Proveedor simulado (reglas). Sin red, determinista.
# --------------------------------------------------------------------------- #
def _sin_acentos(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto.lower()) if unicodedata.category(c) != "Mn")


# categoría -> (palabras clave, etiqueta legible)
_CATEGORIAS = {
    "limpieza": (("sucio", "sucia", "limpi", "mugre", "polvo", "olor", "huele", "mancha", "cucaracha", "basura",
                  "toalla", "sabana"), "limpieza de la habitación"),
    "atencion": (("atencion", "personal", "recepcion", "amable", "grosero", "descortes", "trato", "servicial",
                  "empleado", "staff", "camarer", "nadie solucion", "solucion"), "atención del personal"),
    "gastronomia": (("desayuno", "comida", "cena", "restaurante", "buffet", "almuerzo", "bar ", "cafe"),
                    "gastronomía"),
    "descanso": (("ruido", "ruidos", "ruidoso", "dormir", "descans", "cama", "colchon", "almohada", "silencio"),
                 "descanso y ruido"),
    "ubicacion": (("ubicacion", "ubicado", "cerca", "centro", "lejos", "zona", "transporte"), "ubicación"),
    "instalaciones": (("piscina", "gimnasio", "wifi", "internet", "aire acondicionado", "ascensor", "bano",
                       "ducha", "habitacion", "instalacion", "estacionamiento", "parqueo", "vista"),
                      "instalaciones"),
    "precio": (("precio", "caro", "barato", "costo", "tarifa", "calidad-precio", "calidad precio"),
               "relación calidad-precio"),
    "servicio": (("servicio",), "servicio general"),
}
_ORDEN_PRIORIDAD = ["limpieza", "atencion", "descanso", "gastronomia", "ubicacion", "precio", "instalaciones",
                    "servicio"]


def _detectar_categorias(texto: str) -> list[str]:
    t = _sin_acentos(texto) + " "
    # "no_" pega una palabra con su negación solo cuando importa (no usamos negaciones aquí)
    encontradas = [c for c in _ORDEN_PRIORIDAD if any(p in t for p in _CATEGORIAS[c][0])]
    return encontradas


def _simular_motivo(contexto: dict) -> dict:
    texto = contexto.get("texto", "")
    categorias = _detectar_categorias(texto)
    if not categorias:
        categorias = ["otro"]
    principal = categorias[0]
    etiqueta = _CATEGORIAS[principal][1] if principal in _CATEGORIAS else "experiencia general"
    aspectos = [(_CATEGORIAS[c][1] if c in _CATEGORIAS else "experiencia general") for c in categorias]
    return {"categoria": principal, "motivo_principal": etiqueta, "aspectos": aspectos,
            "resumen": f"El huésped menciona: {', '.join(aspectos)}."}


def _simular_propuesta(contexto: dict) -> dict:
    ruta = contexto["ruta"]
    motivo = contexto["motivo"]
    cat = motivo.get("categoria", "otro")
    tema = motivo.get("motivo_principal", "su experiencia")
    aspectos = ", ".join(motivo.get("aspectos") or [tema])

    if ruta == pol.RUTA_RECUPERACION:
        extra = {"limpieza": "revision_habitacion", "atencion": "contacto_gerencia",
                 "descanso": "cambio_habitacion", "gastronomia": "desayuno_cortesia"}.get(cat, "contacto_gerencia")
        beneficios = [{"tipo": "descuento", "porcentaje": 15},
                      {"tipo": "beneficio", "codigo": "atencion_prioritaria"},
                      {"tipo": "beneficio", "codigo": extra}]
        return {
            "beneficios": beneficios,
            "mensaje_al_huesped": (
                f"Lamentamos sinceramente que su experiencia en cuanto a {tema} no estuviera a la altura. "
                "Queremos recuperar su confianza: proponemos un descuento del 15% en una próxima estadía y "
                "atención prioritaria, sujetos a las políticas del hotel y a la autorización del equipo "
                "responsable. Un miembro de nuestro equipo se pondrá en contacto con usted."),
            "pregunta_seguimiento": None,
            "justificacion": f"Reseña negativa centrada en {aspectos}; se propone una compensación acotada.",
        }
    if ruta == pol.RUTA_FIDELIZACION:
        beneficios = [{"tipo": "beneficio", "codigo": "programa_fidelizacion"},
                      {"tipo": "beneficio", "codigo": "acceso_ofertas_anticipadas"}]
        return {
            "beneficios": beneficios,
            "mensaje_al_huesped": (
                f"¡Muchas gracias por sus palabras sobre {aspectos}! Nos alegra que lo haya disfrutado. "
                "Nos encantaría recibirle de nuevo: le invitamos a unirse a nuestro programa de fidelización "
                "y a conocer antes que nadie nuestras ofertas, sujeto a las condiciones del programa."),
            "pregunta_seguimiento": None,
            "justificacion": f"Reseña positiva sobre {aspectos}; se propone fidelizar con beneficios no monetarios.",
        }
    # atención neutral: nunca descuentos
    return {
        "beneficios": [{"tipo": "beneficio", "codigo": "encuesta_seguimiento"}],
        "mensaje_al_huesped": (
            f"Gracias por compartir su opinión sobre {aspectos}. Nos gustaría conocer mejor su experiencia "
            "para seguir mejorando."),
        "pregunta_seguimiento": f"¿Qué podríamos mejorar en {tema} para que su próxima estadía sea excelente?",
        "justificacion": f"Reseña neutra sobre {aspectos}; se pide más contexto sin ofrecer descuentos.",
    }


# --- Decisiones del agente (simulado por reglas) --------------------------------
_TERMINOS_HOTEL = (
    "habitacion", "hotel", "personal", "desayuno", "servicio", "limpi", "sucio", "sucia", "atencion", "ruido",
    "dormir", "cama", "bano", "piscina", "ubicacion", "precio", "wifi", "recepcion", "comida", "estadia",
    "hospedaje", "hospede", "cuarto", "almuerzo", "cena", "restaurante", "toalla", "sabana", "ducha",
    "aire acondicionado", "ascensor", "estacionamiento", "gimnasio", "camarer", "empleado", "staff", "huesped",
    "alojamiento", "instalacion", "vista", "check-in", "check in", "checkout", "check out", "olor", "huele",
    "colchon", "almohada", "tarifa", "buffet", "gerente", "recomiendo")
_PALABRAS_OPINION = (
    "excelente", "pesimo", "pesima", "horrible", "genial", "malo", "mala", "bueno", "buena", "regular",
    "fantastico", "terrible", "increible", "maravilloso", "decepcionante", "perfecto", "perfecta", "lindo",
    "feo", "fea", "recomiendo", "me gusto", "me encanto", "no me gusto", "odie", "espantoso", "normal", "bien")
_RE_PEDIDO = re.compile(
    r"^\W*(quiero|quisiera|necesito|puedes|puede|pueden|podrias|podria|dame|dime|escribe|traduce|cual es|"
    r"cuanto|cuantos|como (se|hago|puedo|llego)|que es|ayudame|explicame|hola,? (quiero|necesito))"
    r"|\b(receta|tarea de|capital de|chiste|poema|programa en|codigo en)\b")


def _simular_intencion(contexto: dict) -> dict:
    t = _sin_acentos(contexto.get("texto", ""))
    palabras = re.findall(r"[a-z0-9]+", t)
    hotel = any(k in t for k in _TERMINOS_HOTEL)
    opinion = any(k in t for k in _PALABRAS_OPINION)
    es_pedido = bool(_RE_PEDIDO.search(t)) or ("?" in t and not hotel)

    if es_pedido or (not hotel and not opinion and len(palabras) > 3):
        return {"intencion": "fuera_de_alcance", "accion": "responder",
                "razon": "El mensaje es una consulta o pedido que no es una reseña de una estadía.",
                "mensaje_al_usuario": (
                    "Solo puedo analizar reseñas de huéspedes sobre su estadía en el hotel y proponer una "
                    "respuesta o compensación. Tu mensaje está fuera de ese alcance. Si quieres, escribe tu "
                    "opinión sobre la habitación, la atención, la limpieza o el desayuno.")}
    if not hotel and (opinion or len(palabras) <= 3):
        return {"intencion": "falta_informacion", "accion": "pedir_datos",
                "razon": "El comentario no dice a qué aspecto de la estadía se refiere.",
                "mensaje_al_usuario": (
                    "¿Podrías contarnos qué aspecto de tu estadía motivó tu comentario "
                    "(habitación, atención, limpieza, desayuno, ubicación…)?")}
    return {"intencion": "resena", "accion": "analizar", "razon": "Es una reseña sobre la estadía en el hotel.",
            "mensaje_al_usuario": None}


def _simular_accion(contexto: dict) -> dict:
    etiqueta, confianza, umbral = contexto["etiqueta"], contexto.get("confianza"), contexto["umbral"]
    if confianza is None or confianza < umbral or etiqueta not in ("negativo", "positivo", "neutro"):
        return {"accion": "pedir_datos", "razon": "El modelo no está suficientemente seguro del sentimiento.",
                "mensaje_al_usuario": ("¿Podrías contarnos con más detalle qué fue lo que más te gustó o te "
                                       "molestó de tu estadía?")}
    if etiqueta == "neutro":
        return {"accion": "responder", "razon": "Reseña neutra: se responde sin ofrecer compensaciones.",
                "mensaje_al_usuario": None}
    return {"accion": "proponer", "razon": f"Reseña {etiqueta} con confianza suficiente: se propone una acción.",
            "mensaje_al_usuario": None}


class ProveedorSimulado:
    nombre = "simulado"

    def generar_json(self, tarea, sistema, usuario, contexto) -> dict:
        if tarea == "extraer_motivo":
            return _simular_motivo(contexto)
        if tarea == "generar_propuesta":
            return _simular_propuesta(contexto)
        if tarea == "decidir_intencion":
            return _simular_intencion(contexto)
        if tarea == "decidir_accion":
            return _simular_accion(contexto)
        raise LLMError(f"Tarea desconocida para el LLM simulado: {tarea}")


# --------------------------------------------------------------------------- #
# Fábrica
# --------------------------------------------------------------------------- #
_PROVEEDORES = {"gemini": ProveedorGemini, "ollama": ProveedorOllama, "simulado": ProveedorSimulado,
                "anthropic": ProveedorAnthropic, "openai": ProveedorOpenAI}


def obtener_llm():
    """Devuelve el proveedor configurado en LLM_PROVIDER."""
    nombre = config.proveedor_llm()
    clase = _PROVEEDORES.get(nombre)
    if clase is None:
        raise LLMError(f"LLM_PROVIDER='{nombre}' no es válido. Usa: {', '.join(_PROVEEDORES)}.")
    return clase()


def estado_llm() -> dict:
    """Estado del LLM configurado (lo muestra la web y `python -m agente_hoteles.verificar_llm`)."""
    nombre = config.proveedor_llm()
    try:
        llm = obtener_llm()
    except LLMError as exc:
        return {"proveedor": nombre, "modelo": None, "real": False, "disponible": False, "detalle": str(exc)}
    base = {"proveedor": nombre, "modelo": config.modelo_llm(), "real": nombre != "simulado"}
    if nombre == "ollama":
        return {**base, **{k: v for k, v in llm.verificar().items() if k != "modelos"}}
    if nombre == "simulado":
        return {**base, "disponible": True,
                "detalle": "LLM simulado por reglas (no es un modelo de lenguaje real)."}
    tiene_clave = bool(config.clave_llm())
    if nombre == "gemini":
        detalle = "Clave GEMINI_API_KEY configurada." if tiene_clave else "Falta GEMINI_API_KEY en agente_hoteles/.env."
    else:
        detalle = "Clave de API configurada." if tiene_clave else "Falta la clave de API en agente_hoteles/.env."
    return {**base, "disponible": tiene_clave, "detalle": detalle}
