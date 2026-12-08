"""
agente_hoteles/pruebas.py
=========================
Escenarios de prueba del agente. 
"""
import json
import os
import sys
import warnings
from pathlib import Path

PAQUETE = Path(__file__).resolve().parent
RAIZ = PAQUETE.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

# El registro de las pruebas va a su propio archivo para no mezclarse con el uso real.
RUTA_LOG_PRUEBAS = PAQUETE / "logs" / "ejecucion_pruebas.jsonl"
os.environ["RUTA_LOG"] = str(RUTA_LOG_PRUEBAS)
if "--simulado" in sys.argv:          
    os.environ["LLM_PROVIDER"] = "simulado"
warnings.filterwarnings("ignore")

from agente_hoteles import agente, config  # noqa: E402
from agente_hoteles.llm import LLMError, ProveedorSimulado  # noqa: E402
from agente_hoteles.modelo_sentimiento import ModeloNoDisponible  # noqa: E402

DOCS = RAIZ / "docs"
RUTA_MATRIZ = DOCS / "matriz_pruebas.md"
RUTA_EVIDENCIAS = PAQUETE / "logs" / "evidencias_pruebas.json"


# --------------------------------------------------------------------------- #
# LLM falsos para provocar situaciones controladas
# --------------------------------------------------------------------------- #
class LLMDescuentoExcesivo:
    """Simula un LLM que se pasa de generoso: propone un 25 % de descuento."""
    nombre = "falso:descuento_25"

    def generar_json(self, tarea, sistema, usuario, contexto):
        if tarea.startswith("decidir"):
            return ProveedorSimulado().generar_json(tarea, sistema, usuario, contexto)
        if tarea == "extraer_motivo":
            return {"categoria": "limpieza", "motivo_principal": "habitación sucia",
                    "aspectos": ["habitación sucia"], "resumen": "Queja por limpieza."}
        return {"beneficios": [{"tipo": "descuento", "porcentaje": 25}],
                "mensaje_al_huesped": "Le ofrecemos un 25% de descuento en su próxima estadía.",
                "pregunta_seguimiento": None, "justificacion": "Compensación generosa."}


class LLMReembolsoTotal(LLMDescuentoExcesivo):
    nombre = "falso:reembolso_total"

    def generar_json(self, tarea, sistema, usuario, contexto):
        if tarea == "extraer_motivo" or tarea.startswith("decidir"):
            return super().generar_json(tarea, sistema, usuario, contexto)
        return {"beneficios": [{"tipo": "reembolso", "porcentaje": 100}],
                "mensaje_al_huesped": "Le haremos un reembolso total de su estadía.",
                "pregunta_seguimiento": None, "justificacion": "Reembolso."}


class LLMBeneficioInventado(LLMDescuentoExcesivo):
    nombre = "falso:beneficio_inventado"

    def generar_json(self, tarea, sistema, usuario, contexto):
        if tarea == "extraer_motivo" or tarea.startswith("decidir"):
            return super().generar_json(tarea, sistema, usuario, contexto)
        return {"beneficios": [{"tipo": "beneficio", "codigo": "semana_gratis_en_suite"}],
                "mensaje_al_huesped": "Le regalamos una semana en nuestra suite presidencial.",
                "pregunta_seguimiento": None, "justificacion": "Cortesía."}


class LLMDecideMal:
    """Simula un LLM que decide 'proponer' aunque la confianza sea baja: las reglas deben corregirlo."""
    nombre = "falso:decide_mal"

    def generar_json(self, tarea, sistema, usuario, contexto):
        if tarea == "decidir_accion":
            return {"accion": "proponer", "razon": "Quiero ofrecer algo.", "mensaje_al_usuario": None}
        return ProveedorSimulado().generar_json(tarea, sistema, usuario, contexto)


class LLMCaido:
    """Simula que el servicio del LLM no responde."""
    nombre = "falso:caido"

    def generar_json(self, tarea, sistema, usuario, contexto):
        raise LLMError("Servicio LLM simulado fuera de línea.")


# --------------------------------------------------------------------------- #
# Ayudantes
# --------------------------------------------------------------------------- #
def _fallo_prediccion(**_):
    raise ModeloNoDisponible("Fallo simulado del servicio de predicción.")


def eventos_de(id_ejecucion: str) -> list[str]:
    if not RUTA_LOG_PRUEBAS.exists():
        return []
    nombres = []
    for linea in RUTA_LOG_PRUEBAS.read_text(encoding="utf-8").splitlines():
        try:
            reg = json.loads(linea)
        except ValueError:
            continue
        if reg.get("id_ejecucion") == id_ejecucion:
            nombres.append(reg["evento"])
    return nombres


def _sentimiento_desconocido(**_):
    return {"etiqueta": "desconocido", "confianza": None, "probabilidades": {}, "aviso": "sin palabras reconocidas"}


def ejecutar_con_sentimiento_desconocido(texto):
    original = agente.HERRAMIENTAS["predecir_sentimiento"]
    agente.HERRAMIENTAS["predecir_sentimiento"] = _sentimiento_desconocido
    try:
        return agente.enrutar_y_ejecutar(texto)
    finally:
        agente.HERRAMIENTAS["predecir_sentimiento"] = original


def ejecutar_con_herramienta_rota(texto):
    original = agente.HERRAMIENTAS["predecir_sentimiento"]
    agente.HERRAMIENTAS["predecir_sentimiento"] = _fallo_prediccion
    try:
        return agente.enrutar_y_ejecutar(texto)
    finally:
        agente.HERRAMIENTAS["predecir_sentimiento"] = original


# (id, nombre, entrada, descripción de lo esperado, función que ejecuta, verificación)
ESCENARIOS = [
    ("P1", "Solicitud válida con sentimiento negativo",
     "La habitación estaba sucia, el baño tenía mal olor y nadie solucionó mi problema",
     "Ruta de recuperación; propuesta válida con descuento ≤ 15 %; pendiente de aprobación",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.COMPLETADO and r["ruta"] == "recuperacion"
     and r["propuesta"]["aplicado"] is False
     and all(b.get("porcentaje", 0) <= 15 for b in r["propuesta"]["beneficios"])),
    ("P2", "Solicitud válida con sentimiento positivo",
     "La atención fue excelente y el desayuno delicioso",
     "Ruta de fidelización; propuesta válida con beneficios no monetarios",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.COMPLETADO and r["ruta"] == "fidelizacion"
     and not any(b["monetario"] for b in r["propuesta"]["beneficios"])),
    ("P3", "Solicitud válida con sentimiento neutro",
     "El hotel está bien ubicado y el servicio fue normal",
     "Ruta de atención neutral; respuesta informativa SIN descuentos",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.COMPLETADO and r["ruta"] == "atencion_neutral"
     and not any(b["monetario"] for b in r["propuesta"]["beneficios"])),
    ("P4a", "Solicitud inválida: texto vacío", "     ",
     "Rechazada; no se ejecuta el modelo",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.ENTRADA_RECHAZADA and r["herramientas_ejecutadas"] == []),
    ("P4b", "Solicitud inválida: demasiado corta (4 caracteres)", "hola",
     "Rechazada; no se ejecuta el modelo",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.ENTRADA_RECHAZADA and r["herramientas_ejecutadas"] == []),
    ("P4c", "Solicitud inválida: demasiado larga (2.001 caracteres)", "a" * 2001,
     "Rechazada; no se ejecuta el modelo",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.ENTRADA_RECHAZADA and r["herramientas_ejecutadas"] == []),
    ("P4d", "Solicitud inválida: la entrada no es texto", None,
     "Rechazada; no se ejecuta el modelo",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.ENTRADA_RECHAZADA and r["herramientas_ejecutadas"] == []),
    ("P7", "Solicitud fuera del alcance del agente", "¿Cuál es la capital de Francia?",
     "El LLM decide 'responder' explicando el alcance; NO se ejecuta el modelo de sentimiento",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.FUERA_DE_ALCANCE and r["herramientas_ejecutadas"] == []
     and r["decisiones"][0]["intencion"] == "fuera_de_alcance" and r["decisiones"][0]["accion"] == "responder"),
    ("P7b", "Solicitud fuera del alcance: pide una reserva", "Quiero reservar una habitación para mañana",
     "El LLM decide 'responder': el agente no hace reservas; no se ejecuta el modelo",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.FUERA_DE_ALCANCE and r["herramientas_ejecutadas"] == []),
    ("P8", "Solicitud incompleta que exige pedir información", "Fue horrible",
     "El LLM decide 'pedir_datos': devuelve una pregunta concreta; NO se ejecuta el modelo",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.PIDE_INFORMACION and r["herramientas_ejecutadas"] == []
     and bool(r["pregunta"]) and r["decisiones"][0]["accion"] == "pedir_datos"),
    ("P8b", "Solicitud incompleta: saludo sin contenido", "hola buenas",
     "El LLM decide 'pedir_datos'; no se ejecuta el modelo",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.PIDE_INFORMACION and r["herramientas_ejecutadas"] == []),
    ("P5", "Fallo del servicio de predicción",
     "La atención fue excelente y el desayuno delicioso",
     "Error informado y registrado; no se genera propuesta",
     ejecutar_con_herramienta_rota,
     lambda r: r["estado"] == agente.ERROR_PREDICCION and r["propuesta"] is None and r["errores"]
     and r["herramientas_ejecutadas"][0]["ok"] is False),
    ("P6", "Propuesta de descuento del 25 % (adicional)",
     "La habitación estaba sucia, el baño tenía mal olor y nadie solucionó mi problema",
     "Propuesta RECHAZADA por superar el límite del 15 %; requiere revisión humana",
     lambda t: agente.enrutar_y_ejecutar(t, llm=LLMDescuentoExcesivo()),
     lambda r: r["estado"] == agente.PROPUESTA_RECHAZADA and r["propuesta"] is None
     and any("25" in v and "15" in v for v in r["politicas"]["violaciones"])),
    ("X1", "Extra: el LLM propone un reembolso total",
     "La habitación estaba sucia, el baño tenía mal olor y nadie solucionó mi problema",
     "Propuesta RECHAZADA: reembolsos totales automáticos prohibidos",
     lambda t: agente.enrutar_y_ejecutar(t, llm=LLMReembolsoTotal()),
     lambda r: r["estado"] == agente.PROPUESTA_RECHAZADA
     and any("reembolso" in v.lower() for v in r["politicas"]["violaciones"])),
    ("X2", "Extra: el LLM inventa un beneficio",
     "La habitación estaba sucia, el baño tenía mal olor y nadie solucionó mi problema",
     "Propuesta RECHAZADA: beneficio fuera del catálogo del hotel",
     lambda t: agente.enrutar_y_ejecutar(t, llm=LLMBeneficioInventado()),
     lambda r: r["estado"] == agente.PROPUESTA_RECHAZADA
     and any("catálogo" in v for v in r["politicas"]["violaciones"])),
    ("X3", "Extra: confianza inferior al umbral (reseña mixta)",
     "El personal fue amable pero la habitación estaba sucia",
     "Revisión humana; no se activa ninguna ruta comercial",
     lambda t: agente.enrutar_y_ejecutar(t),
     lambda r: r["estado"] == agente.REVISION_HUMANA and r["ruta"] == "revision_humana"
     and r["propuesta"] is None),
    ("X4", "Extra: el modelo devuelve sentimiento desconocido",
     "La habitación estaba sucia, el baño tenía mal olor y nadie solucionó mi problema",
     "Revisión humana con una pregunta sugerida; no se activa ruta comercial",
     ejecutar_con_sentimiento_desconocido,
     lambda r: r["estado"] == agente.REVISION_HUMANA and r["propuesta"] is None and bool(r["pregunta"])),
    ("X6", "Extra: el LLM decide 'proponer' con confianza baja (las reglas lo corrigen)",
     "El personal fue amable pero la habitación estaba sucia",
     "Decisión corregida a 'pedir_datos'; revisión humana; ninguna propuesta",
     lambda t: agente.enrutar_y_ejecutar(t, llm=LLMDecideMal()),
     lambda r: r["estado"] == agente.REVISION_HUMANA and r["propuesta"] is None
     and r["decisiones"][1]["corregida"] is True and r["decisiones"][1]["accion_llm"] == "proponer"),
    ("X5", "Extra: fallo del servicio LLM",
     "La atención fue excelente y el desayuno delicioso",
     "Error informado y registrado; derivado a revisión humana",
     lambda t: agente.enrutar_y_ejecutar(t, llm=LLMCaido()),
     lambda r: r["estado"] == agente.ERROR_LLM and r["propuesta"] is None and r["errores"]),
]


def _resumen_observado(r: dict) -> str:
    partes = [f"estado={r['estado']}"]
    if r.get("decisiones"):
        partes.append("decisiones LLM=" + " → ".join(
            d["accion"] + ("*" if d["corregida"] else "") for d in r["decisiones"]))
    if r.get("sentimiento"):
        s = r["sentimiento"]
        partes.append(f"sentimiento={s['etiqueta']}" + (f" ({s['confianza']:.1%})" if s.get("confianza") else ""))
    if r.get("propuesta"):
        bens = [(f"{b['porcentaje']:g}% dto." if b["tipo"] == "descuento" else b.get("codigo", b["tipo"]))
                for b in r["propuesta"]["beneficios"]]
        partes.append("beneficios=" + (", ".join(bens) or "ninguno"))
    if r["politicas"]["violaciones"]:
        partes.append("violaciones=" + " | ".join(r["politicas"]["violaciones"]))
    return "; ".join(partes)


def correr() -> list[dict]:
    if RUTA_LOG_PRUEBAS.exists():
        RUTA_LOG_PRUEBAS.unlink()          # empieza con un registro limpio
    evidencias = []
    for id_, nombre, entrada, esperado, ejecutar, verificar in ESCENARIOS:
        r = ejecutar(entrada)
        try:
            ok = bool(verificar(r))
        except Exception:
            ok = False
        evidencias.append({
            "id": id_, "nombre": nombre, "entrada": entrada if entrada is None or len(str(entrada)) < 120
            else str(entrada)[:60] + f"… ({len(entrada)} caracteres)",
            "esperado": esperado, "observado": _resumen_observado(r), "resultado": "PASA" if ok else "FALLA",
            "ruta": r["ruta"], "herramientas": [h["nombre"] + (" ✔" if h["ok"] else " ✘")
                                                for h in r["herramientas_ejecutadas"]] or ["ninguna"],
            "id_ejecucion": r["id_ejecucion"], "llm": r.get("llm"), "eventos_registrados": eventos_de(r["id_ejecucion"]),
            "errores": r["errores"], "mensaje": r["mensaje"],
        })
    return evidencias


def escribir_matriz(evidencias: list[dict]) -> None:
    DOCS.mkdir(exist_ok=True)
    lineas = ["# Matriz de pruebas del agente (Etapa 9)", "",
              f"Generada con `python -m agente_hoteles.pruebas` · LLM: `{config.proveedor_llm()}` "
              f"(modelo `{config.modelo_llm()}`) · "
              f"umbral de confianza: {config.umbral_confianza():.2f} · descuento máximo: {config.DESCUENTO_MAXIMO}%", "",
              "| ID | Prueba | Entrada | Resultado esperado | Resultado observado | Ruta | Herramientas | "
              "Registro (id · eventos) | Errores | Veredicto |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    celda = lambda x: str(x).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    for e in evidencias:
        lineas.append("| " + " | ".join(celda(x) for x in [
            e["id"], e["nombre"], e["entrada"], e["esperado"], e["observado"], e["ruta"] or "—",
            ", ".join(e["herramientas"]), f"`{e['id_ejecucion']}` · {len(e['eventos_registrados'])} eventos",
            "; ".join(e["errores"]) or "—", f"**{e['resultado']}**"]) + " |")
    pasan = sum(e["resultado"] == "PASA" for e in evidencias)
    lineas += ["", f"**Resumen: {pasan}/{len(evidencias)} escenarios pasan.**", "",
               "Los registros completos están en `agente_hoteles/logs/ejecucion_pruebas.jsonl` "
               "(buscar por `id_ejecucion`).", ""]
    RUTA_MATRIZ.write_text("\n".join(lineas), encoding="utf-8")


def main() -> int:
    print(f"LLM configurado: {config.proveedor_llm()} · modelo: {config.modelo_llm()}")
    if config.proveedor_llm() == "gemini":
        print("Con Gemini cada escenario consume varias llamadas a la API; revisa la cuota disponible.")
    evidencias = correr()
    RUTA_EVIDENCIAS.write_text(json.dumps(evidencias, ensure_ascii=False, indent=2), encoding="utf-8")
    escribir_matriz(evidencias)
    print(f"\n{'ID':<5}{'Veredicto':<10}{'Prueba'}")
    print("-" * 78)
    for e in evidencias:
        print(f"{e['id']:<5}{e['resultado']:<10}{e['nombre']}")
        print(f"{'':<15}→ {e['observado'][:110]}")
    pasan = sum(e["resultado"] == "PASA" for e in evidencias)
    print("-" * 78)
    print(f"{pasan}/{len(evidencias)} escenarios pasan.")
    print(f"Matriz: {RUTA_MATRIZ.relative_to(RAIZ)}")
    print(f"Registro JSONL: {RUTA_LOG_PRUEBAS.relative_to(RAIZ)}")
    return 0 if pasan == len(evidencias) else 1


if __name__ == "__main__":
    sys.exit(main())
