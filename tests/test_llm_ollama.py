"""
Pruebas del proveedor Ollama contra un SERVIDOR OLLAMA FALSO que habla el mismo protocolo
(/api/tags y /api/chat). Demuestran que el agente envía los prompts por HTTP a un LLM y
usa lo que responde. No requieren Ollama instalado.
"""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agente_hoteles import agente, config, llm as modulo_llm  # noqa: E402
from agente_hoteles.llm import LLMError, ProveedorOllama, ProveedorSimulado  # noqa: E402

NEGATIVA = "La habitación estaba sucia, el baño tenía mal olor y nadie solucionó mi problema"


class OllamaFalso:
    """Servidor HTTP local que imita a Ollama y responde según el prompt recibido."""

    def __init__(self, modelos=("llama3.2:latest",), modo="normal"):
        self.modelos, self.modo, self.peticiones = list(modelos), modo, []
        outer = self

        class Manejador(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silencio
                pass

            def _enviar(self, codigo, cuerpo):
                datos = json.dumps(cuerpo).encode()
                self.send_response(codigo)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(datos)))
                self.end_headers()
                self.wfile.write(datos)

            def do_GET(self):
                if self.path == "/api/tags":
                    self._enviar(200, {"models": [{"name": n} for n in outer.modelos]})
                else:
                    self._enviar(404, {"error": "no existe"})

            def do_POST(self):
                cuerpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.peticiones.append(cuerpo)
                if cuerpo["model"] not in outer.modelos and f"{cuerpo['model']}:latest" not in outer.modelos:
                    return self._enviar(404, {"error": f"model '{cuerpo['model']}' not found"})
                contenido = outer.responder(cuerpo["messages"])
                self._enviar(200, {"message": {"role": "assistant", "content": contenido}, "done": True})

        self.servidor = HTTPServer(("127.0.0.1", 0), Manejador)
        self.url = f"http://127.0.0.1:{self.servidor.server_port}"
        threading.Thread(target=self.servidor.serve_forever, daemon=True).start()

    def responder(self, mensajes) -> str:
        sistema, usuario = mensajes[0]["content"], mensajes[1]["content"]
        if self.modo == "texto_basura":
            return "no sé qué decir"
        if self.modo == "json_con_fences":
            return "```json\n" + self._json(sistema, usuario) + "\n```"
        return self._json(sistema, usuario)

    @staticmethod
    def _json(sistema, usuario) -> str:
        sim = ProveedorSimulado()
        texto = (re.search(r'"""\n(.*?)\n"""', usuario, re.S) or [None, ""])[1]
        if "filtro de entrada" in sistema:
            return json.dumps(sim.generar_json("decidir_intencion", "", "", {"texto": texto}))
        if "decisor de un agente" in sistema:
            datos = json.loads(usuario.split("herramienta de sentimiento:\n")[1])
            return json.dumps(sim.generar_json("decidir_accion", "", "", {
                "etiqueta": datos["sentimiento"], "confianza": datos["confianza"],
                "umbral": datos["umbral_confianza"], "texto": texto}))
        if "analista de experiencia" in sistema:
            return json.dumps(sim.generar_json("extraer_motivo", "", "", {"texto": texto}))
        datos = json.loads(usuario.split("el motivo viene del paso 1):\n")[1].split("\n\nTU PROPUESTA")[0])
        ruta = re.search(r"Objetivo de esta ruta \((\w+)\)", sistema).group(1)
        return json.dumps(sim.generar_json("generar_propuesta", "", "", {
            "ruta": ruta, "motivo": datos["motivo_identificado"], "sentimiento": datos["sentimiento"]}))

    def cerrar(self):
        self.servidor.shutdown()


@pytest.fixture
def ollama(monkeypatch, tmp_path):
    servidor = OllamaFalso()
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_HOST", servidor.url)
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2")
    monkeypatch.setenv("RUTA_LOG", str(tmp_path / "log.jsonl"))
    yield servidor
    servidor.cerrar()


def test_el_agente_usa_ollama_de_extremo_a_extremo(ollama):
    r = agente.enrutar_y_ejecutar(NEGATIVA)
    assert r["estado"] == agente.COMPLETADO and r["ruta"] == "recuperacion"
    assert r["llm"] == "ollama:llama3.2"
    # 2 llamadas de decisión + 2 de la cadena = 4 peticiones reales al "modelo"
    assert len(ollama.peticiones) == 4
    assert all(p["format"] == "json" and p["stream"] is False and p["model"] == "llama3.2"
               for p in ollama.peticiones)
    # la salida del paso 1 viaja dentro del prompt del paso 2
    assert "motivo_identificado" in ollama.peticiones[3]["messages"][1]["content"]


def test_ollama_fuera_de_alcance_decide_sin_usar_la_herramienta(ollama):
    r = agente.enrutar_y_ejecutar("¿Cuál es la capital de Francia?")
    assert r["estado"] == agente.FUERA_DE_ALCANCE and r["herramientas_ejecutadas"] == []
    assert len(ollama.peticiones) == 1


def test_ollama_tolera_json_dentro_de_fences(ollama):
    ollama.modo = "json_con_fences"
    assert agente.enrutar_y_ejecutar(NEGATIVA)["estado"] == agente.COMPLETADO


def test_ollama_con_respuesta_basura_informa_error_del_llm(ollama):
    ollama.modo = "texto_basura"
    r = agente.enrutar_y_ejecutar(NEGATIVA)
    assert r["estado"] == agente.ERROR_LLM and r["herramientas_ejecutadas"] == []
    assert len(ollama.peticiones) == 2          # un reintento por JSON inválido


def test_ollama_apagado_da_un_mensaje_claro(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")      # puerto sin servidor
    monkeypatch.setenv("RUTA_LOG", str(tmp_path / "log.jsonl"))
    r = agente.enrutar_y_ejecutar(NEGATIVA)
    assert r["estado"] == agente.ERROR_LLM
    assert any("Ollama" in e and "ollama serve" in e for e in r["errores"])


def test_ollama_con_modelo_no_descargado_indica_el_comando(ollama, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "modelo-que-no-existe")
    r = agente.enrutar_y_ejecutar(NEGATIVA)
    assert r["estado"] == agente.ERROR_LLM
    assert any("ollama pull modelo-que-no-existe" in e for e in r["errores"])


def test_estado_llm_de_ollama(ollama, monkeypatch):
    est = modulo_llm.estado_llm()
    assert est["proveedor"] == "ollama" and est["real"] is True and est["disponible"] is True
    monkeypatch.setenv("OLLAMA_MODEL", "otro")
    est = modulo_llm.estado_llm()
    assert est["disponible"] is False and "ollama pull otro" in est["detalle"]


def test_estado_llm_simulado_se_declara_no_real(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "simulado")
    est = modulo_llm.estado_llm()
    assert est["real"] is False and est["disponible"] is True


@pytest.mark.parametrize("entrada, esperado", [
    ("", "http://127.0.0.1:11434"), ("127.0.0.1:11434", "http://127.0.0.1:11434"),
    ("0.0.0.0:11434", "http://127.0.0.1:11434"), ("http://localhost:9999/", "http://localhost:9999"),
    ("miservidor", "http://miservidor:11434")])
def test_url_ollama_se_normaliza(monkeypatch, entrada, esperado):
    monkeypatch.setenv("OLLAMA_HOST", entrada)
    assert config.url_ollama() == esperado


def test_timeout_mayor_para_modelos_locales(monkeypatch):
    monkeypatch.delenv("LLM_TIMEOUT", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert config.timeout_llm() == 120.0
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    assert config.timeout_llm() == 30.0


def test_endpoint_estado_llm(monkeypatch):
    from fastapi.testclient import TestClient
    from api.main import app
    monkeypatch.setenv("LLM_PROVIDER", "simulado")
    with TestClient(app) as c:
        d = c.get("/api/agente/llm").json()
    assert d["proveedor"] == "simulado" and d["real"] is False
