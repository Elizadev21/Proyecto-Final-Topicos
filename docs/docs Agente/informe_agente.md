# Informe técnico — Asistente de Compensaciones y Fidelización

## 1. Introducción
Sobre el clasificador de sentimiento de reseñas de hoteles del Parcial 1, se construyó un agente que usa la clasificación para decidir qué flujo ejecutar y proponer una acción comercial que respete las políticas del hotel.

## Versión del proyecto base
| Dato | Valor |
|---|---|
| Proyecto base | Parcial 1 — Tópicos (análisis de sentimiento de reseñas de hoteles) |
| Repositorio | https://github.com/Elizadev21/Parcial1-Topicos |
| Rama / etiqueta | `main` / `entrega-final` |
| Commit base | `93d1491` — *Merge pull request #5 from Elizadev21/feat/document* (2026-11-02) |
| Modelo reutilizado | `artefactos/modelo_final.joblib` (regresión logística + TF-IDF), **sin reentrenar** |
| Entorno de referencia | Python 3.12 · scikit-learn 1.8.0 · nltk 3.9.2 · numpy 2.5.4 · fastapi 0.115.12 |

## 2. Arquitectura
| Componente | Implementación |
|---|---|
| Aplicación web | React + Vite + Tailwind (`frontend/`), sección "Asistente" |
| Backend | FastAPI (`api/main.py`): `POST /api/agente`, `GET /api/agente/registros` |
| Agente | `agente_hoteles/agente.py` (validación, Router, coordinación) |
| LLM | `agente_hoteles/llm.py`: **Google Gemini mediante API (por defecto)**|
| Modelo ML | `modelo_final.joblib` vía `agente_hoteles/modelo_sentimiento.py` (sin reentrenar) |
| Registros | `agente_hoteles/logs/ejecucion.jsonl` (JSONL) |

## 3. Patrones agénticos
Se implementan tres patrones: Tool Use, Router y especialistas, Prompt chaining. 

| Patrón | Dónde interviene | Archivo |
|---|---|---|
| **Tool Use** | El agente solicita `predecir_sentimiento(texto)` (modelo del Parcial 1) y usa su resultado real (etiqueta y confianza) para decidir. Las llamadas están acotadas (herramientas registradas, máximo 3 por ejecución) y se registran. | `agente.py` (`usar_herramienta`), `modelo_sentimiento.py` |
| **Router y especialistas** | Dirige la solicitud a un flujo especializado: *recuperación* (negativo), *fidelización* (positivo) o *atención neutral* (neutro); o a *revisión humana* si la confianza es baja. | `agente.py`, `especialistas/` |
| **Prompt Chaining** | Dentro del especialista: el paso 1 (extraer el motivo) produce un JSON que es entrada del paso 2 (generar la propuesta). | `prompt_chaining.py` |
| *Human in the loop (parcial)* | Toda propuesta con beneficios queda `pendiente_de_aprobacion` por la gerencia o recepción; el agente nunca aplica nada. | `herramientas/politicas.py` |

### Decisión del LLM durante la ejecución
El modelo de lenguaje decide **en dos momentos** si corresponde *pedir datos*, *responder* o *proponer* (`decision.py`):

| Momento | Información que usa | Decisiones posibles |
|---|---|---|
| 1. Según la **solicitud** | El texto del usuario | `resena` → analizar · `falta_informacion` → **pedir datos** · `fuera_de_alcance` → **responder** (sin usar herramientas) |
| 2. Según el **resultado de la herramienta** | Etiqueta y confianza del modelo | **proponer** (negativo/positivo con confianza suficiente) · **responder** (neutro) · **pedir datos** (confianza baja o dudosa) |

El código **acota** al LLM (`acotar_accion`): si elige algo que las reglas no permiten (por ejemplo, *proponer* con
confianza inferior al umbral), la decisión se corrige y el cambio queda registrado (`corregida: true`). Así el modelo
de lenguaje decide, pero no puede saltarse los límites del negocio.

## 4. Herramientas
`predecir_sentimiento(texto)`; `validar_resena(texto)`; `registrar_evento(evento)`; `validar_propuesta(propuesta, ruta)`.

## 5. Políticas y límites
El LLM solo propone; `politicas.validar_propuesta` aprueba o rechaza con código Python
(descuento ≤ 15 %, sin reembolso total, catálogo cerrado de beneficios, mensajes sin promesas extra).

## 6. Flujo de ejecución
flowchart TD
  A[Usuario ingresa reseña] --> B[Backend /api/agente]
  B --> C{Validar tipo, longitud y contenido}
  C -- inválida --> X[Informar error y registrar]
  C -- válida --> C2{LLM decide según la solicitud}
  C2 -- fuera de alcance --> FA[Responder: explicar el alcance]
  C2 -- falta información --> PI[Pedir datos al usuario]
  C2 -- es una reseña --> D[Tool Use: predecir_sentimiento]
  D -- fallo --> E[Informar error y registrar]
  D --> F{LLM decide según el resultado, acotado por reglas}
  F -- pedir datos --> R[Revisión humana o pedir más información]
  F -- proponer / responder --> G{Router}
  G -- negativo --> H[Especialista de recuperación]
  G -- positivo --> I[Especialista de fidelización]
  G -- neutro --> J[Especialista de atención neutral]
  H & I & J --> K[Prompt Chaining paso 1: extraer motivo]
  K --> L[Prompt Chaining paso 2: generar propuesta]
  L --> M{Validar políticas en Python}
  M -- no permitida --> N[Bloquear y pedir revisión]
  M -- permitida --> O[Mostrar resultado: pendiente de aprobación]
  X & FA & PI & E & R & N & O --> P[Registrar en JSONL]

## 7. Pruebas y evidencias
`python -m agente_hoteles.pruebas` ejecuta **19 escenarios** con el LLM configurado (Gemini por defecto) y genera
`docs/matriz_pruebas.md` (entrada, esperado, observado, ruta, herramientas, registro y errores). El LLM usado queda indicado en la cabecera de la matriz.

| Escenario |

| Solicitud válida que usa el modelo del primer parcial | P1 (negativa) |
| Solicitud válida que activa una ruta distinta | P2 (fidelización) y P3 (atención neutral) |
| Solicitud incompleta que exige pedir información | **P8 / P8b** ("Fue horrible", "hola buenas") |
| Solicitud fuera del alcance | **P7 / P7b** ("¿Cuál es la capital de Francia?", "Quiero reservar…") |
| Fallo del servicio de predicción con respuesta clara | P5 |

Además: entradas inválidas (P4), descuento del 25 % (P6), reembolso total, beneficio inventado, confianza baja,
sentimiento desconocido, **el LLM que decide mal y las reglas lo corrigen (X6)** y fallo del LLM (X5).
`python -m pytest` ejecuta **122 pruebas** (24 de la base y 98 nuevas), incluidas pruebas de proveedores contra servicios falsos. 

## 8. Conclusiones
El agente convierte un clasificador en un flujo decisional con límites claros: el ML decide la ruta, el LLM redacta,
y el código Python —no el LLM— decide qué se puede ofrecer. Limitaciones: la clase neutra es la más débil del modelo
(F1 0,42), por lo que con el umbral 0,50 una parte de las reseñas neutras va a revisión humana. Con un LLM
real cada reseña usa 4 llamadas (2 de decisión y 2 de la cadena) y, si la propuesta incumple las políticas, una quinta
para corregirla. Un modelo local pequeño es más lento y menos fino al redactar; por eso las decisiones se normalizan y
las reglas en Python acotan siempre lo que el LLM puede proponer. El proveedor simulado queda solo para desarrollo.
