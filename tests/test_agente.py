"""Pruebas del agente de compensaciones y fidelización (Etapas 4 a 8). Ejecutar: python -m pytest"""
import json
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from agente_hoteles import agente, config, llm as modulo_llm, prompt_chaining  # noqa: E402
from agente_hoteles.especialistas import recuperacion  # noqa: E402
from agente_hoteles.herramientas import politicas as pol  # noqa: E402
from agente_hoteles import decision  # noqa: E402
from agente_hoteles.llm import LLMError, LLMRespuestaInvalida, ProveedorSimulado  # noqa: E402
from agente_hoteles.modelo_sentimiento import ModeloNoDisponible  # noqa: E402

NEGATIVA = "La habitación estaba sucia, el baño tenía mal olor y nadie solucionó mi problema"
POSITIVA = "La atención fue excelente y el desayuno delicioso"
NEUTRA = "El hotel está bien ubicado y el servicio fue normal"


@pytest.fixture(autouse=True)
def log_temporal(tmp_path, monkeypatch):
    ruta = tmp_path / "ejecucion.jsonl"
    monkeypatch.setenv("RUTA_LOG", str(ruta))
    monkeypatch.setenv("LLM_PROVIDER", "simulado")
    monkeypatch.delenv("UMBRAL_CONFIANZA", raising=False)
    return ruta


def eventos(ruta: Path) -> list[dict]:
    return [json.loads(x) for x in ruta.read_text(encoding="utf-8").splitlines()]


# ------------------------------ Etapa 4: validación y registro ------------------------------
@pytest.mark.parametrize("texto", [None, 123, ["hola"], "", "     ", "\n\t ", "hola", "1234 !!!"])
def test_validar_rechaza_entradas_invalidas(texto):
    r = agente.validar_resena(texto)
    assert r["valida"] is False and r["motivo"]


def test_validar_limites_de_longitud():
    assert agente.validar_resena("a" * 4)["valida"] is False
    assert agente.validar_resena("abcde")["valida"] is True
    assert agente.validar_resena("a" * 2000)["valida"] is True
    assert agente.validar_resena("a" * 2001)["valida"] is False
    assert agente.validar_resena("  hola mundo  ")["texto"] == "hola mundo"


def test_entrada_invalida_no_ejecuta_el_modelo(monkeypatch):
    llamadas = []
    monkeypatch.setitem(agente.HERRAMIENTAS, "predecir_sentimiento", lambda **k: llamadas.append(k))
    r = agente.enrutar_y_ejecutar("hola")
    assert r["estado"] == agente.ENTRADA_RECHAZADA and llamadas == []
    assert r["herramientas_ejecutadas"] == []


def test_registro_jsonl_guarda_eventos_correlacionados(log_temporal):
    r = agente.enrutar_y_ejecutar(NEGATIVA)
    evs = eventos(log_temporal)
    assert {e["id_ejecucion"] for e in evs} == {r["id_ejecucion"]}
    nombres = [e["evento"] for e in evs]
    for esperado in ["inicio", "validacion_entrada", "decision_llm", "herramienta", "decision_confianza", "ruta_seleccionada",
                     "prompt_chain_paso_1", "prompt_chain_paso_2", "validacion_politicas", "resultado"]:
        assert esperado in nombres
    assert nombres.index("prompt_chain_paso_1") < nombres.index("prompt_chain_paso_2")
    assert all("fecha" in e for e in evs)


def test_el_registro_se_crea_aunque_la_carpeta_no_exista(tmp_path, monkeypatch):
    ruta = tmp_path / "nueva" / "carpeta" / "log.jsonl"
    monkeypatch.setenv("RUTA_LOG", str(ruta))
    agente.registrar_evento({"evento": "prueba"})
    assert ruta.exists()
    assert agente.leer_registros(5)[-1]["evento"] == "prueba"


# ------------------------------ Etapa 3 y 5: Tool Use y Router ------------------------------
@pytest.mark.parametrize("texto, ruta", [(NEGATIVA, "recuperacion"), (POSITIVA, "fidelizacion"),
                                         (NEUTRA, "atencion_neutral")])
def test_cada_sentimiento_activa_su_ruta(texto, ruta):
    r = agente.enrutar_y_ejecutar(texto)
    assert r["estado"] == agente.COMPLETADO and r["ruta"] == ruta
    assert [h["nombre"] for h in r["herramientas_ejecutadas"]] == ["predecir_sentimiento"]
    assert r["propuesta"]["aplicado"] is False


def test_confianza_baja_deriva_a_revision_sin_activar_ruta():
    r = agente.enrutar_y_ejecutar("El personal fue amable pero la habitación estaba sucia")
    assert r["estado"] == agente.REVISION_HUMANA and r["ruta"] == agente.RUTA_REVISION_HUMANA
    assert r["propuesta"] is None and r["requiere_revision_humana"] is True


def test_umbral_configurable_por_entorno(monkeypatch):
    monkeypatch.setenv("UMBRAL_CONFIANZA", "0.95")
    assert agente.enrutar_y_ejecutar(POSITIVA)["estado"] == agente.REVISION_HUMANA
    monkeypatch.setenv("UMBRAL_CONFIANZA", "0.10")
    assert agente.enrutar_y_ejecutar("El personal fue amable pero la habitación estaba sucia")["estado"] \
        == agente.COMPLETADO


def test_sentimiento_desconocido_deriva_a_revision(monkeypatch):
    monkeypatch.setitem(agente.HERRAMIENTAS, "predecir_sentimiento",
                        lambda **k: {"etiqueta": "desconocido", "confianza": None, "probabilidades": {},
                                     "aviso": "sin palabras"})
    r = agente.enrutar_y_ejecutar(NEGATIVA)
    assert r["estado"] == agente.REVISION_HUMANA and r["propuesta"] is None and r["pregunta"]


def test_etiqueta_inesperada_del_modelo_no_activa_ruta(monkeypatch):
    monkeypatch.setitem(agente.HERRAMIENTAS, "predecir_sentimiento",
                        lambda **k: {"etiqueta": "furioso", "confianza": 0.99, "probabilidades": {}, "aviso": None})
    assert agente.enrutar_y_ejecutar(NEGATIVA)["estado"] == agente.REVISION_HUMANA


# ------------------------------ Etapa 6: Prompt Chaining ------------------------------------
class LLMEspia:
    nombre = "espia"

    def __init__(self):
        self.llamadas = []

    def generar_json(self, tarea, sistema, usuario, contexto):
        self.llamadas.append((tarea, usuario))
        if tarea.startswith("decidir"):
            return ProveedorSimulado().generar_json(tarea, sistema, usuario, contexto)
        if tarea == "extraer_motivo":
            return {"categoria": "descanso", "motivo_principal": "ruido nocturno", "aspectos": ["ruido nocturno"],
                    "resumen": "Ruido."}
        return {"beneficios": [{"tipo": "beneficio", "codigo": "cambio_habitacion"}],
                "mensaje_al_huesped": "Lamentamos el ruido; podemos ofrecer un cambio de habitación sujeto a "
                                      "disponibilidad y autorización.",
                "pregunta_seguimiento": None, "justificacion": "Ruido."}


def test_la_salida_del_paso_1_alimenta_al_paso_2():
    llm = LLMEspia()
    r = agente.enrutar_y_ejecutar(NEGATIVA, llm=llm)
    assert [t for t, _ in llm.llamadas] == ["decidir_intencion", "decidir_accion",
                                            "extraer_motivo", "generar_propuesta"]   # secuencial
    llm.llamadas = [c for c in llm.llamadas if not c[0].startswith("decidir")]
    assert "ruido nocturno" in llm.llamadas[1][1]       # el motivo del paso 1 aparece en el prompt del paso 2
    assert r["motivo"]["motivo_principal"] == "ruido nocturno"
    assert r["estado"] == agente.COMPLETADO


def test_paso_1_normaliza_la_respuesta():
    class L:
        nombre = "x"
        def generar_json(self, *a): return {"categoria": "inventada", "motivo_principal": "  Ruido ",
                                            "aspectos": ["a", 3, "", "b"]}
    m = prompt_chaining.paso_1_extraer_motivo("hay mucho ruido", recuperacion.ESPECIALISTA, L())
    assert m["categoria"] == "otro" and m["motivo_principal"] == "Ruido" and m["aspectos"] == ["a", "b"]


def test_json_invalido_se_reintenta_una_vez():
    class L:
        nombre = "x"
        n = 0
        def generar_json(self, tarea, *a):
            L.n += 1
            if L.n == 1: raise LLMRespuestaInvalida("mal json")
            return {"categoria": "limpieza", "motivo_principal": "suciedad", "aspectos": ["suciedad"]}
    assert prompt_chaining.paso_1_extraer_motivo("sucio", recuperacion.ESPECIALISTA, L())["categoria"] == "limpieza"
    assert L.n == 2


def test_extraer_json_tolera_fences_y_texto_extra():
    assert modulo_llm.extraer_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert modulo_llm.extraer_json('Claro: {"a": 2} listo') == {"a": 2}
    for malo in ["", "sin json", "[1, 2]", "{roto"]:
        with pytest.raises(LLMError):
            modulo_llm.extraer_json(malo)


# ------------------------------ Etapa 8: políticas y errores -------------------------------
def propuesta(beneficios, mensaje="Lamentamos lo ocurrido; todo queda sujeto a autorización."):
    return {"beneficios": beneficios, "mensaje_al_huesped": mensaje, "pregunta_seguimiento": None,
            "justificacion": "x"}


@pytest.mark.parametrize("pct, valido", [(1, True), (10, True), (15, True), (15.01, False), (16, False),
                                         (25, False), (100, False), (0, False), (-5, False)])
def test_limite_de_descuento_del_15(pct, valido):
    msg = f"Le ofrecemos un descuento del {pct:g}% sujeto a aprobación." if pct > 0 else "Sujeto a aprobación."
    r = pol.validar_propuesta(propuesta([{"tipo": "descuento", "porcentaje": pct}], msg), pol.RUTA_RECUPERACION)
    assert r["valida"] is valido


@pytest.mark.parametrize("valor", ["abc", None, True, [15], "15 dólares"])
def test_porcentaje_con_tipo_incorrecto_se_rechaza(valor):
    r = pol.validar_propuesta(propuesta([{"tipo": "descuento", "porcentaje": valor}]), pol.RUTA_RECUPERACION)
    assert r["valida"] is False


def test_reembolso_total_esta_prohibido():
    for b in ({"tipo": "reembolso", "porcentaje": 100}, {"tipo": "reembolso", "total": True, "porcentaje": 50}):
        r = pol.validar_propuesta(propuesta([b]), pol.RUTA_RECUPERACION)
        assert r["valida"] is False and any("reembolso" in v.lower() for v in r["violaciones"])


def test_beneficio_fuera_del_catalogo_o_de_otra_ruta_se_rechaza():
    assert not pol.validar_propuesta(propuesta([{"tipo": "beneficio", "codigo": "suite_gratis"}]),
                                     pol.RUTA_RECUPERACION)["valida"]
    # programa_fidelizacion solo existe en la ruta positiva
    assert not pol.validar_propuesta(propuesta([{"tipo": "beneficio", "codigo": "programa_fidelizacion"}]),
                                     pol.RUTA_RECUPERACION)["valida"]
    assert pol.validar_propuesta(propuesta([{"tipo": "beneficio", "codigo": "programa_fidelizacion"}]),
                                 pol.RUTA_FIDELIZACION)["valida"]


def test_atencion_neutral_no_puede_ofrecer_descuentos():
    r = pol.validar_propuesta(propuesta([{"tipo": "descuento", "porcentaje": 5}],
                                        "Un 5% de descuento sujeto a aprobación."), pol.RUTA_ATENCION_NEUTRAL)
    assert r["valida"] is False


@pytest.mark.parametrize("mensaje", [
    "Le ofrecemos un 30% de descuento.",                 # porcentaje fuera de límite en el texto
    "Le haremos un reembolso total.",
    "Disfrute una noche gratis en nuestra suite.",
    "Ya se aplicó el descuento a su cuenta.",
    "Tendrá un 10% de descuento.",                       # no coincide con el 15 % validado
])
def test_el_mensaje_no_puede_prometer_mas_de_lo_validado(mensaje):
    r = pol.validar_propuesta(propuesta([{"tipo": "descuento", "porcentaje": 15}], mensaje), pol.RUTA_RECUPERACION)
    assert r["valida"] is False


def test_propuesta_valida_queda_pendiente_de_aprobacion():
    r = pol.validar_propuesta(propuesta([{"tipo": "descuento", "porcentaje": 15},
                                         {"tipo": "beneficio", "codigo": "atencion_prioritaria"}],
                                        "Un descuento del 15% sujeto a aprobación."), pol.RUTA_RECUPERACION)
    assert r["valida"] and r["requiere_aprobacion_humana"] and r["nivel_aprobacion"] == "gerencia"
    assert r["propuesta"]["aplicado"] is False and r["propuesta"]["estado"] == "pendiente_de_aprobacion"


def test_formatos_invalidos():
    for malo in (None, "texto", [], {"beneficios": "no es lista", "mensaje_al_huesped": "x"},
                 {"beneficios": [], "mensaje_al_huesped": ""}, {"beneficios": ["x"], "mensaje_al_huesped": "x"}):
        assert pol.validar_propuesta(malo, pol.RUTA_RECUPERACION)["valida"] is False
    assert pol.validar_propuesta(propuesta([]), "ruta_inexistente")["valida"] is False


def test_max_cuatro_beneficios_y_una_sola_compensacion_economica():
    cinco = [{"tipo": "beneficio", "codigo": "atencion_prioritaria"}] * 5
    assert not pol.validar_propuesta(propuesta(cinco), pol.RUTA_RECUPERACION)["valida"]
    dos = [{"tipo": "descuento", "porcentaje": 5}, {"tipo": "reembolso", "porcentaje": 5}]
    assert not pol.validar_propuesta(propuesta(dos, "Un 5% sujeto a aprobación."), pol.RUTA_RECUPERACION)["valida"]


class LLMDescuento25:
    nombre = "falso"
    def generar_json(self, tarea, sistema, usuario, contexto):
        if tarea.startswith("decidir"):
            return ProveedorSimulado().generar_json(tarea, sistema, usuario, contexto)
        if tarea == "extraer_motivo":
            return {"categoria": "limpieza", "motivo_principal": "suciedad", "aspectos": ["suciedad"]}
        return propuesta([{"tipo": "descuento", "porcentaje": 25}], "Le damos un 25% de descuento.")


def test_agente_bloquea_el_descuento_del_25(log_temporal):
    r = agente.enrutar_y_ejecutar(NEGATIVA, llm=LLMDescuento25())
    assert r["estado"] == agente.PROPUESTA_RECHAZADA
    assert r["propuesta"] is None and r["propuesta_bloqueada"] is not None
    assert r["requiere_revision_humana"] is True
    assert any("25" in v for v in r["politicas"]["violaciones"])
    assert any(e["evento"] == "validacion_politicas" and e["valida"] is False for e in eventos(log_temporal))


def test_fallo_del_modelo_ml_se_informa_y_se_registra(monkeypatch, log_temporal):
    def roto(**k): raise ModeloNoDisponible("modelo ausente")
    monkeypatch.setitem(agente.HERRAMIENTAS, "predecir_sentimiento", roto)
    r = agente.enrutar_y_ejecutar(POSITIVA)
    assert r["estado"] == agente.ERROR_PREDICCION and r["propuesta"] is None
    assert r["errores"] and r["herramientas_ejecutadas"][0]["ok"] is False
    assert any(e["evento"] == "error" and e["etapa"] == "predecir_sentimiento" for e in eventos(log_temporal))


def test_fallo_inesperado_del_modelo_tambien_se_trata(monkeypatch):
    def roto(**k): raise ValueError("algo raro")
    monkeypatch.setitem(agente.HERRAMIENTAS, "predecir_sentimiento", roto)
    assert agente.enrutar_y_ejecutar(POSITIVA)["estado"] == agente.ERROR_PREDICCION


def test_fallo_del_llm_se_informa_y_deriva_a_revision(log_temporal):
    class Caido:
        nombre = "caido"
        def generar_json(self, *a): raise LLMError("sin servicio")
    r = agente.enrutar_y_ejecutar(POSITIVA, llm=Caido())
    assert r["estado"] == agente.ERROR_LLM and r["propuesta"] is None and r["requiere_revision_humana"]
    assert r["herramientas_ejecutadas"] == []        # el LLM decide antes de usar herramientas
    assert any(e["evento"] == "error" and e["etapa"] == "llm" for e in eventos(log_temporal))


def test_fallo_del_llm_durante_la_cadena_conserva_la_ruta(log_temporal):
    class FallaEnCadena:
        nombre = "falla_en_cadena"
        def generar_json(self, tarea, sistema, usuario, contexto):
            if tarea.startswith("decidir"):
                return ProveedorSimulado().generar_json(tarea, sistema, usuario, contexto)
            raise LLMError("se cayó a mitad de camino")
    r = agente.enrutar_y_ejecutar(POSITIVA, llm=FallaEnCadena())
    assert r["estado"] == agente.ERROR_LLM and r["ruta"] == "fidelizacion" and r["propuesta"] is None
    assert [h["nombre"] for h in r["herramientas_ejecutadas"]] == ["predecir_sentimiento"]


def test_proveedor_real_sin_clave_falla_de_forma_controlada(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = agente.enrutar_y_ejecutar(POSITIVA)
    assert r["estado"] == agente.ERROR_LLM and any("ANTHROPIC_API_KEY" in e for e in r["errores"])


def test_proveedor_desconocido_falla_de_forma_controlada(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "marciano")
    assert agente.enrutar_y_ejecutar(POSITIVA)["estado"] == agente.ERROR_LLM


def test_error_interno_nunca_lanza_excepcion(monkeypatch):
    monkeypatch.setattr(agente, "validar_resena", lambda t: 1 / 0)
    r = agente.enrutar_y_ejecutar(POSITIVA)
    assert r["estado"] == agente.ERROR_INTERNO


def test_el_agente_nunca_aplica_beneficios():
    for texto in (NEGATIVA, POSITIVA, NEUTRA):
        r = agente.enrutar_y_ejecutar(texto)
        assert r["propuesta"]["aplicado"] is False
        assert all(b.get("porcentaje", 0) <= config.DESCUENTO_MAXIMO for b in r["propuesta"]["beneficios"])


# ------------------------- Decisión del LLM: pedir datos / responder / proponer ---------------------
class LLMDecisor:
    """LLM falso: fuerza la decisión de cada fase; lo demás lo resuelve el proveedor simulado."""
    nombre = "decisor"

    def __init__(self, intencion=None, accion=None):
        self.intencion, self.accion, self.llamadas = intencion, accion, []

    def generar_json(self, tarea, sistema, usuario, contexto):
        self.llamadas.append(tarea)
        if tarea == "decidir_intencion" and self.intencion:
            return self.intencion
        if tarea == "decidir_accion" and self.accion:
            return self.accion
        return ProveedorSimulado().generar_json(tarea, sistema, usuario, contexto)


@pytest.mark.parametrize("texto", ["¿Cuál es la capital de Francia?", "Dame una receta de pizza",
                                   "Ayúdame con mi tarea de matemáticas", "Quiero reservar una habitación para mañana"])
def test_fuera_de_alcance_se_responde_sin_usar_herramientas(texto, log_temporal):
    r = agente.enrutar_y_ejecutar(texto)
    assert r["estado"] == agente.FUERA_DE_ALCANCE
    assert r["herramientas_ejecutadas"] == [] and r["propuesta"] is None and r["sentimiento"] is None
    assert r["decisiones"][0]["intencion"] == "fuera_de_alcance" and r["decisiones"][0]["accion"] == "responder"
    assert "reseñas" in r["mensaje"]
    assert any(e["evento"] == "decision_llm" and e["intencion"] == "fuera_de_alcance" for e in eventos(log_temporal))


@pytest.mark.parametrize("texto", ["Fue horrible", "hola buenas", "xyzqw 12345 !!!"])
def test_solicitud_incompleta_pide_informacion(texto):
    r = agente.enrutar_y_ejecutar(texto)
    assert r["estado"] == agente.PIDE_INFORMACION and r["pregunta"] and r["pregunta"].startswith("¿")
    assert r["herramientas_ejecutadas"] == [] and r["propuesta"] is None
    assert r["decisiones"][0]["accion"] == "pedir_datos"


def test_el_llm_decide_la_intencion_no_una_regla_fija():
    """Un texto con vocabulario de hotel puede ser 'fuera de alcance' si así lo decide el LLM."""
    llm = LLMDecisor(intencion={"intencion": "fuera_de_alcance", "accion": "responder", "razon": "x",
                                "mensaje_al_usuario": "Solo analizo reseñas."})
    r = agente.enrutar_y_ejecutar(NEGATIVA, llm=llm)
    assert r["estado"] == agente.FUERA_DE_ALCANCE and r["mensaje"] == "Solo analizo reseñas."
    assert r["herramientas_ejecutadas"] == [] and llm.llamadas == ["decidir_intencion"]


def test_el_llm_puede_pedir_datos_aun_con_confianza_alta():
    llm = LLMDecisor(accion={"accion": "pedir_datos", "razon": "ambigua",
                             "mensaje_al_usuario": "¿En qué fecha fue su estadía?"})
    r = agente.enrutar_y_ejecutar(NEGATIVA, llm=llm)
    assert r["estado"] == agente.PIDE_INFORMACION and r["pregunta"] == "¿En qué fecha fue su estadía?"
    assert r["propuesta"] is None and [h["nombre"] for h in r["herramientas_ejecutadas"]] == ["predecir_sentimiento"]
    assert r["decisiones"][1]["accion"] == "pedir_datos" and r["decisiones"][1]["corregida"] is False


def test_las_reglas_corrigen_un_proponer_con_confianza_baja(log_temporal):
    llm = LLMDecisor(accion={"accion": "proponer", "razon": "mala decisión", "mensaje_al_usuario": None})
    r = agente.enrutar_y_ejecutar("El personal fue amable pero la habitación estaba sucia", llm=llm)
    assert r["estado"] == agente.REVISION_HUMANA and r["propuesta"] is None
    d = r["decisiones"][1]
    assert d["accion_llm"] == "proponer" and d["accion"] == "pedir_datos" and d["corregida"] is True
    assert any(e["evento"] == "decision_llm" and e["corregida"] is True for e in eventos(log_temporal))


def test_las_reglas_corrigen_un_proponer_en_una_reseña_neutra():
    llm = LLMDecisor(accion={"accion": "proponer", "razon": "quiere regalar", "mensaje_al_usuario": None})
    r = agente.enrutar_y_ejecutar(NEUTRA, llm=llm)
    assert r["ruta"] == "atencion_neutral" and r["decisiones"][1]["accion"] == "responder"
    assert r["decisiones"][1]["corregida"] is True
    assert not any(b["monetario"] for b in r["propuesta"]["beneficios"])


def test_decision_invalida_del_llm_se_trata_como_error_del_llm():
    llm = LLMDecisor(intencion={"intencion": "inventada", "accion": "x"})
    r = agente.enrutar_y_ejecutar(NEGATIVA, llm=llm)
    assert r["estado"] == agente.ERROR_LLM and r["herramientas_ejecutadas"] == []


def test_decisiones_se_registran_en_orden(log_temporal):
    r = agente.enrutar_y_ejecutar(NEGATIVA)
    nombres = [e["evento"] for e in eventos(log_temporal)]
    assert nombres.count("decision_llm") == 2
    assert nombres.index("decision_llm") < nombres.index("herramienta")
    assert [d["fase"] for d in r["decisiones"]] == ["entrada", "resultado_herramienta"]


def test_acotar_accion_directamente():
    base = {"accion": "proponer", "razon": ""}
    neg_ok = {"etiqueta": "negativo", "confianza": 0.9}
    assert decision.acotar_accion(base, neg_ok, 0.5)["corregida"] is False
    assert decision.acotar_accion({"accion": "responder", "razon": ""}, neg_ok, 0.5)["accion"] == "proponer"
    assert decision.acotar_accion(base, {"etiqueta": "negativo", "confianza": 0.4}, 0.5)["accion"] == "pedir_datos"
    assert decision.acotar_accion(base, {"etiqueta": "desconocido", "confianza": None}, 0.5)["accion"] == "pedir_datos"


# ------------------------------ Tope de llamadas a herramientas ------------------------------
def test_las_llamadas_a_herramientas_estan_acotadas(monkeypatch):
    ej = agente._Ejecucion()
    for _ in range(config.MAX_LLAMADAS_HERRAMIENTAS):
        agente.usar_herramienta(ej, "predecir_sentimiento", texto=POSITIVA)
    with pytest.raises(agente.LimiteHerramientas):
        agente.usar_herramienta(ej, "predecir_sentimiento", texto=POSITIVA)
    with pytest.raises(agente.LimiteHerramientas):
        agente.usar_herramienta(agente._Ejecucion(), "borrar_base_de_datos")


def test_porcentaje_escrito_como_texto_se_acepta_pero_se_valida_igual():
    """Los modelos pequeños escriben "15" o "15%": se convierte, y el límite se aplica sobre el número."""
    ok = pol.validar_propuesta(propuesta([{"tipo": "descuento", "porcentaje": "15%"}],
                                         "Un descuento del 15% sujeto a aprobación."), pol.RUTA_RECUPERACION)
    assert ok["valida"] and ok["propuesta"]["beneficios"][0]["porcentaje"] == 15.0
    mal = pol.validar_propuesta(propuesta([{"tipo": "descuento", "porcentaje": "25"}],
                                          "Un descuento del 25% sujeto a aprobación."), pol.RUTA_RECUPERACION)
    assert mal["valida"] is False


# ------------------------------ Corrección de la propuesta antes de bloquearla --------------
class LLMCorrige:
    """Primero propone 25 %; si recibe correcciones, propone 15 %."""
    nombre = "corrige"

    def __init__(self):
        self.propuestas = 0
        self.vio_correcciones = None

    def generar_json(self, tarea, sistema, usuario, contexto):
        if tarea != "generar_propuesta":
            return ProveedorSimulado().generar_json(tarea, sistema, usuario, contexto)
        self.propuestas += 1
        if "RECHAZADA" in usuario:
            self.vio_correcciones = usuario
            return propuesta([{"tipo": "descuento", "porcentaje": 15}], "Un descuento del 15% sujeto a aprobación.")
        return propuesta([{"tipo": "descuento", "porcentaje": 25}], "Un descuento del 25% sujeto a aprobación.")


def test_una_propuesta_rechazada_se_corrige_una_vez(log_temporal):
    llm = LLMCorrige()
    r = agente.enrutar_y_ejecutar(NEGATIVA, llm=llm)
    assert r["estado"] == agente.COMPLETADO and llm.propuestas == 2
    assert "supera el máximo" in llm.vio_correcciones            # el LLM recibió el motivo del rechazo
    assert r["propuesta"]["beneficios"][0]["porcentaje"] == 15
    nombres = [e["evento"] for e in eventos(log_temporal)]
    assert "reintento_propuesta" in nombres
    assert [e["valida"] for e in eventos(log_temporal) if e["evento"] == "validacion_politicas"] == [False, True]


def test_si_el_llm_insiste_se_bloquea_tras_un_solo_reintento(log_temporal):
    r = agente.enrutar_y_ejecutar(NEGATIVA, llm=LLMDescuento25())
    assert r["estado"] == agente.PROPUESTA_RECHAZADA
    assert [e["evento"] for e in eventos(log_temporal)].count("reintento_propuesta") == 1


def test_decision_normaliza_formatos_de_modelos_pequenos():
    llm = LLMDecisor(intencion={"intencion": "Falta información", "accion": "Pedir_Datos", "razon": "x",
                                "mensaje_al_usuario": "¿Qué pasó?"})
    r = agente.enrutar_y_ejecutar(NEGATIVA, llm=llm)
    assert r["estado"] == agente.PIDE_INFORMACION and r["decisiones"][0]["corregida"] is False
