"""Configuración común de las pruebas: nunca dependen de Ollama ni de internet (salvo el servidor falso)."""
import pytest


@pytest.fixture(autouse=True)
def llm_simulado_por_defecto(monkeypatch):
    """agente_hoteles/.env puede traer LLM_PROVIDER=ollama; las pruebas usan el LLM simulado
    (o un servidor Ollama falso local) para ser rápidas y reproducibles."""
    monkeypatch.setenv("LLM_PROVIDER", "simulado")
