"""Pruebas de la Etapa 1: el modelo del Parcial 1 como herramienta (Tool Use)."""
import subprocess
import sys
from pathlib import Path

import pytest

from agente_hoteles import modelo_sentimiento as ms
from agente_hoteles.modelo_sentimiento import ModeloNoDisponible, predecir_sentimiento

RAIZ = Path(__file__).resolve().parents[1]
CLAVES = {"etiqueta", "confianza", "probabilidades", "aviso"}


@pytest.mark.parametrize("texto, esperada", [
    ("La habitación estaba sucia, el baño tenía mal olor y nadie solucionó mi problema", "negativo"),
    ("La atención fue excelente y el desayuno delicioso", "positivo"),
    ("El hotel está bien ubicado y el servicio fue normal", "neutro"),
])
def test_tres_sentimientos_del_plan(texto, esperada):
    r = predecir_sentimiento(texto)
    assert set(r) == CLAVES
    assert r["etiqueta"] == esperada
    assert 0 < r["confianza"] <= 1
    assert abs(sum(r["probabilidades"].values()) - 1) < 1e-3
    assert r["probabilidades"][esperada] == r["confianza"]


def test_texto_sin_vocabulario_es_desconocido():
    r = predecir_sentimiento("xyzqw 12345 !!!")
    assert r["etiqueta"] == ms.ETIQUETA_DESCONOCIDA
    assert r["confianza"] is None and r["aviso"]


def test_entrada_que_no_es_texto():
    for malo in (None, 123, ["hola"]):
        with pytest.raises(TypeError):
            predecir_sentimiento(malo)


def test_modelo_ausente_lanza_error_claro(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "_modelo", None)
    with pytest.raises(ModeloNoDisponible):
        ms.cargar_modelo(tmp_path / "no_existe.joblib")


def test_importable_desde_otro_directorio(tmp_path):
    """El plan exige que se pueda llamar desde otro archivo Python, sin depender del cwd."""
    codigo = (f"import sys; sys.path.insert(0, {str(RAIZ)!r}); "
              "from agente_hoteles.modelo_sentimiento import predecir_sentimiento as p; "
              "print(p('Pésimo servicio, nunca volveré')['etiqueta'])")
    salida = subprocess.run([sys.executable, "-W", "ignore", "-c", codigo], cwd=tmp_path,
                            capture_output=True, text=True, check=True)
    assert salida.stdout.strip().splitlines()[-1] == "negativo"
