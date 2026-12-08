"""
agente_hoteles/verificar_llm.py
===============================
Comprueba que el LLM configurado en agente_hoteles/.env funciona ANTES de la defensa.

    python -m agente_hoteles.verificar_llm

  1. Muestra el proveedor y el modelo configurados.
  2. Comprueba la configuración del proveedor (con Gemini valida la clave configurada).
  3. Hace una llamada real de calentamiento (carga el modelo en memoria) y mide el tiempo.
  4. Ejecuta el agente con una reseña de ejemplo y muestra las decisiones del LLM.

Termina con código 0 si todo funciona y 1 si algo falla.
"""
import sys
import time
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
warnings.filterwarnings("ignore")

from agente_hoteles import agente, config, decision, llm as modulo_llm  # noqa: E402


def main() -> int:
    estado = modulo_llm.estado_llm()
    print(f"Proveedor : {estado['proveedor']}")
    print(f"Modelo    : {estado.get('modelo')}")
    print(f"LLM real  : {'sí' if estado['real'] else 'NO (simulado por reglas)'}")
    print(f"Estado    : {'OK' if estado['disponible'] else 'FALLA'} — {estado['detalle']}")
    if not estado["disponible"]:
        return 1
    llm = modulo_llm.obtener_llm()

    print("\nLlamada de calentamiento (la primera con el proveedor configurado puede tardar mientras carga el modelo)…")
    t0 = time.perf_counter()
    try:
        d = decision.decidir_intencion("La habitación estaba sucia y el personal no ayudó", llm)
    except modulo_llm.LLMError as exc:
        print(f"FALLA: {exc}")
        return 1
    print(f"  {time.perf_counter() - t0:.1f} s · intención={d['intencion']} · acción={d['accion']}")

    print("\nEjecución completa del agente con una reseña de ejemplo…")
    t0 = time.perf_counter()
    r = agente.enrutar_y_ejecutar("La habitación estaba sucia, el baño tenía mal olor y nadie solucionó mi problema",
                                  llm=llm)
    print(f"  {time.perf_counter() - t0:.1f} s · estado={r['estado']} · ruta={r['ruta']} · llm={r['llm']}")
    for dec in r["decisiones"]:
        print(f"  decisión [{dec['fase']}]: {dec['accion']}" + (" (corregida)" if dec["corregida"] else ""))
    if r["errores"]:
        print("  errores:", *r["errores"], sep="\n    ")
    ok = r["estado"] in (agente.COMPLETADO, agente.PROPUESTA_RECHAZADA, agente.REVISION_HUMANA)
    print("\n" + ("Todo listo para la defensa." if ok and not r["errores"] else "Revisa los mensajes anteriores."))
    return 0 if ok and not r["errores"] else 1


if __name__ == "__main__":
    sys.exit(main())
