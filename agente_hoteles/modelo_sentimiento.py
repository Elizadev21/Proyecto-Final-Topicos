"""
Agente_hoteles/modelo_sentimiento.py
====================================
Herramienta (Tool Use) del agente: envuelve el modelo del Parcial 1
(artefactos/modelo_final.joblib) SIN reentrenarlo.
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  
if str(RAIZ) not in sys.path:  
    sys.path.insert(0, str(RAIZ)) 

import joblib   

RUTA_MODELO = RAIZ / "artefactos" / "modelo_final.joblib"
ETIQUETA_DESCONOCIDA = "desconocido"

_modelo = None 

class ModeloNoDisponible(RuntimeError):
    """El modelo no se pudo cargar (archivo ausente o corrupto)."""

def cargar_modelo(ruta: Path = RUTA_MODELO):
    """Carga el pipeline una sola vez y lo guarda en caché."""
    global _modelo
    if _modelo is None:
        try:
            _modelo = joblib.load(ruta)
        except Exception as exc:
            raise ModeloNoDisponible(f"No se pudo cargar el modelo desde {ruta}: {exc}") from exc
    return _modelo

def predecir_sentimiento(texto: str) -> dict: 
    """Clasifica UNA reseña. Devuelve un diccionario estandarizado."""
    if not isinstance(texto, str): 
        raise TypeError("predecir_sentimiento espera un texto (str).")
    modelo = cargar_modelo() #recupera el modelo que ya fue entrenado o reutiliza
    try: #intentar
        rasgos = modelo.named_steps["prep"].transform([texto]) 
        if rasgos.nnz == 0: 
            return {"etiqueta": ETIQUETA_DESCONOCIDA, "confianza": None, "probabilidades": {},
                    "aviso": "El modelo no reconoce ninguna palabra de la reseña."}   
        clf = modelo.named_steps["clf"]  #Se encarga de decidir que sentimiento tiene cada resena
        probs = clf.predict_proba(rasgos)[0] 
    except Exception as exc:
        raise ModeloNoDisponible(f"Falló la ejecución del modelo: {exc}") from exc
    por_clase = {str(c): round(float(p), 4) for c, p in zip(clf.classes_, probs)} 
    etiqueta = max(por_clase, key=por_clase.get)
    return {"etiqueta": etiqueta, "confianza": por_clase[etiqueta], 
            "probabilidades": por_clase, "aviso": None}


if __name__ == "__main__":
    import json
    ejemplos = [
        "La habitación estaba sucia, el baño tenía mal olor y nadie solucionó mi problema",
        "La atención fue excelente y el desayuno delicioso",
        "El hotel está bien ubicado y el servicio fue normal",
        "jajajaja",
    ]
    for e in ejemplos:
        print(e, "->", json.dumps(predecir_sentimiento(e), ensure_ascii=False))
