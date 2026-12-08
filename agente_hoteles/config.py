"""
agente_hoteles/config.py
========================
Configuración central del agente. Lee `agente_hoteles/.env` (si existe) y las
variables de entorno del sistema. Las variables del sistema tienen prioridad.

Todas las funciones leen el entorno en el momento de la llamada, así las pruebas
pueden cambiar la configuración sin reiniciar el proceso.
"""
import os
from pathlib import Path

try:  # python-dotenv es opcional: sin él solo se usan las variables del sistema
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PAQUETE = Path(__file__).resolve().parent
RAIZ = PAQUETE.parent

if load_dotenv is not None:
    load_dotenv(PAQUETE / ".env", override=False)

# --- Límites de entrada (Etapa 4) -------------------------------------------
LONGITUD_MINIMA = 5
LONGITUD_MAXIMA = 2000

# --- Políticas comerciales (Etapa 2 / 8) ------------------------------------
DESCUENTO_MAXIMO = 15  # porcentaje; es un límite del negocio, no se cambia por .env

# --- Límites de ejecución ----------------------------------------------------
MAX_LLAMADAS_HERRAMIENTAS = 3  # tope de llamadas a herramientas por ejecución (acota al agente)


def _numero(nombre: str, defecto: float) -> float:
    try:
        return float(os.getenv(nombre, defecto))
    except (TypeError, ValueError):
        return defecto


def umbral_confianza() -> float:
    """Confianza mínima del clasificador para activar una ruta comercial (0 a 1)."""
    valor = _numero("UMBRAL_CONFIANZA", 0.50)
    return min(max(valor, 0.0), 1.0)


def ruta_log() -> Path:
    """Archivo JSONL donde se registran las ejecuciones."""
    configurada = os.getenv("RUTA_LOG")
    return Path(configurada) if configurada else PAQUETE / "logs" / "ejecucion.jsonl"


# --- LLM ---------------------------------------------------------------------
def proveedor_llm() -> str:
    """'gemini' (API de Google), 'ollama' (local), 'simulado', 'anthropic' u 'openai'."""
    return os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"


MODELO_OLLAMA_DEFECTO = "llama3.2"
MODELO_GEMINI_DEFECTO = "gemini-2.5-flash"


def modelo_llm() -> str:
    proveedor = proveedor_llm()
    if proveedor == "ollama":
        return os.getenv("OLLAMA_MODEL", "").strip() or os.getenv("LLM_MODEL", "").strip() or MODELO_OLLAMA_DEFECTO
    defecto = {"gemini": MODELO_GEMINI_DEFECTO, "anthropic": "claude-haiku-5-5",
               "openai": "gpt-4o-mini"}.get(proveedor, "simulado")
    return os.getenv("LLM_MODEL", "").strip() or defecto


def url_ollama() -> str:
    """Dirección del servidor Ollama. Acepta OLLAMA_HOST con o sin 'http://' (como lo usa Ollama)."""
    host = os.getenv("OLLAMA_HOST", "").strip() or "http://127.0.0.1:11434"
    if "://" not in host:
        host = "http://" + host
    host = host.replace("://0.0.0.0", "://127.0.0.1").rstrip("/")
    if host.count(":") == 1:          # sin puerto -> el de Ollama por defecto
        host += ":11434"
    return host


def clave_llm() -> str:
    proveedor = proveedor_llm()
    nombre = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
              "openai": "OPENAI_API_KEY"}.get(proveedor, "")
    return os.getenv(nombre, "").strip() if nombre else ""


def url_base_openai() -> str:
    return os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")


def timeout_llm() -> float:
    """Segundos máximos de espera. Un modelo local necesita más tiempo (la primera llamada lo carga)."""
    defecto = 120.0 if proveedor_llm() == "ollama" else 30.0
    return _numero("LLM_TIMEOUT", defecto)


# Si la propuesta incumple las políticas, se le pide UNA corrección al LLM antes de bloquearla.
REINTENTOS_PROPUESTA = 1
