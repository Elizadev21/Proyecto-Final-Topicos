# Asistente de Compensaciones y Fidelización (Recovery & Upsell Agent)

Agente construido sobre el modelo de sentimiento de reseñas de hoteles del Parcial 1. Integra **Google Gemini mediante API** como modelo de lenguaje: interpreta la solicitud, decide la acción dentro de las reglas del agente y redacta las propuestas. El clasificador de sentimiento sigue siendo el modelo de aprendizaje automático entrenado en el proyecto.

## Requisitos
- Python 3.11 o superior (probado con 3.12).
- Node.js 20 o superior.
- Una clave de API de Google AI Studio para Gemini: https://aistudio.google.com/apikey
- Visual Studio Code.

## Puesta en marcha en Visual Studio Code
1. Abre una terminal en la raíz del proyecto y ejecuta:

   **Windows (PowerShell)**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r agente_hoteles/requirements.txt
   cd frontend; npm install; cd ..
   ```

   **macOS / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r agente_hoteles/requirements.txt
   (cd frontend && npm install)
   ```

2. **Configurar la API de Gemini**
   - En la carpeta `agente_hoteles`, crea un archivo llamado `.env` copiando el contenido de `.env.example`.
   - Abre `agente_hoteles/.env` y reemplaza `PEGA_AQUI_TU_API_KEY` por tu clave de Google AI Studio.
   - Guarda el archivo. No compartas esa clave ni subas el `.env` a GitHub.
   - La configuración inicial es:
     ```env
     LLM_PROVIDER=gemini
     LLM_MODEL=gemini-2.5-flash
     GEMINI_API_KEY=TU_CLAVE_REAL
     UMBRAL_CONFIANZA=0.50
     LLM_TIMEOUT=60
     ```

3. **Verificar Gemini** desde la raíz:
   ```bash
   python -m agente_hoteles.verificar_llm
   ```
   La verificación comprueba que existe la clave y realiza una llamada real a Gemini. Necesitas conexión a internet y que tu proyecto/cuenta tenga acceso a la API.

4. **Levantar la aplicación** en dos terminales, ambas desde la raíz:

   | Terminal | Comando | URL |
   |---|---|---|
   | 1 · API | `python -m uvicorn api.main:app --port 8000` | http://127.0.0.1:8000/docs |
   | 2 · Web | `cd frontend` y luego `npm run dev` | http://127.0.0.1:5173 |

5. Abre http://127.0.0.1:5173, baja a **Asistente de compensaciones y fidelización**, elige un ejemplo y pulsa **Ejecutar agente**. Puedes consultar el registro de ejecución al final de la sección.

## Configuración del LLM (`agente_hoteles/.env`)

- `LLM_PROVIDER=gemini`: selecciona Google Gemini.
- `LLM_MODEL=gemini-2.5-flash`: modelo usado por defecto; puedes cambiarlo por otro modelo compatible y habilitado para tu clave.
- `GEMINI_API_KEY`: clave privada obtenida desde Google AI Studio.
- `LLM_TIMEOUT=60`: tiempo máximo de espera por llamada, en segundos.
- `UMBRAL_CONFIANZA=0.50`: confianza mínima del clasificador de sentimiento para activar una ruta comercial.


## Qué hace Gemini dentro del agente

En una ejecución normal, Gemini recibe varias tareas:
1. Decide si la entrada es una reseña, si falta información o si está fuera del alcance.
2. Interpreta el resultado del clasificador de sentimiento y propone una acción, siempre limitada por las reglas del código.
3. Extrae el motivo principal de la reseña.
4. Redacta una propuesta de respuesta/beneficio. Si incumple las políticas, se le puede solicitar una corrección.

**Importante:** Gemini no reemplaza al modelo de machine learning que clasifica el sentimiento. El clasificador ML produce la etiqueta y su confianza; Gemini interpreta el contexto y genera decisiones/textos. Las políticas del proyecto siguen validándose en Python. El agente solo propone beneficios: no ejecuta descuentos ni reembolsos; requieren aprobación humana.

## Docker
El proyecto conserva su configuración Docker. Para usar Gemini desde un contenedor, asegúrate de pasar `LLM_PROVIDER`, `GEMINI_API_KEY` y `LLM_MODEL` como variables de entorno al servicio API. No escribas la clave directamente en el `docker-compose.yml`.

## Mapa del plan → archivos

| Componente | Archivo |
|---|---|
| Configuración del proveedor | `agente_hoteles/config.py` |
| Cliente Gemini y proveedores | `agente_hoteles/llm.py` |
| Decisiones del LLM | `agente_hoteles/decision.py` |
| Clasificador de sentimiento ML | `agente_hoteles/modelo_sentimiento.py` |
| Router y flujo del agente | `agente_hoteles/agente.py` |
| Especialistas | `agente_hoteles/especialistas/` |
| Políticas | `agente_hoteles/herramientas/politicas.py` |
| Verificación del LLM | `agente_hoteles/verificar_llm.py` |

