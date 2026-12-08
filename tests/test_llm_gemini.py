"""Pruebas unitarias del adaptador Gemini; no consumen cuota ni acceden a internet."""
from agente_hoteles import config
from agente_hoteles.llm import ProveedorGemini


def test_configuracion_gemini(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "clave-de-prueba")
    assert config.modelo_llm() == "gemini-2.5-flash"
    assert config.clave_llm() == "clave-de-prueba"


def test_proveedor_gemini_envia_solicitud_json(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "clave-de-prueba")
    proveedor = ProveedorGemini()
    capturado = {}

    def post(url, cabeceras, cuerpo):
        capturado.update(url=url, cabeceras=cabeceras, cuerpo=cuerpo)
        return {"candidates": [{"content": {"parts": [{"text": '{"accion":"analizar"}'}]}}]}

    monkeypatch.setattr(proveedor, "_post", post)
    resultado = proveedor.generar_json("tarea", "instrucciones", "mensaje", {})
    assert resultado == {"accion": "analizar"}
    assert "gemini-2.5-flash:generateContent" in capturado["url"]
    assert capturado["cabeceras"]["x-goog-api-key"] == "clave-de-prueba"
    assert capturado["cuerpo"]["generationConfig"]["responseMimeType"] == "application/json"
