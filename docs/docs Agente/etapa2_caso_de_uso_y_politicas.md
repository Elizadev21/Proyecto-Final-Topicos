# Caso de uso y políticas del agente

## Caso de uso
**Asistente de Compensaciones y Fidelización**
Recibe la reseña de un huésped, la clasifica con el modelo del Parcial 1 y, según el sentimiento,
**propone** una acción comercial acotada. No emite descuentos ni reembolsos: propone, valida con código y deja a una persona autorizada.

| Entrada | Salida |
|---|---|
| Una reseña (texto, 5 a 2.000 caracteres) | `estado`, sentimiento y confianza, ruta, motivo identificado, propuesta validada (beneficios + mensaje), resultado de políticas, herramientas ejecutadas, errores |

## Alcance: qué hace y qué NO hace
- **Sí:** analizar reseñas de huéspedes sobre su estadía y proponer una respuesta o compensación.
- **No (fuera de alcance):** reservas, preguntas generales u otras tareas → el LLM decide *responder* explicando el alcance.
- **Incompleto:** comentarios demasiado vagos ("fue horrible") → el LLM decide *pedir datos* con una pregunta concreta.

## Rutas
| Sentimiento | Ruta | Objetivo | Puede ofrecer |
|---|---|---|---|
| negativo | Recuperación | Recuperar la confianza | Descuento ≤ 15 % y/o beneficios no monetarios |
| positivo | Fidelización | Que vuelva | Beneficios no monetarios (programa, ofertas) y, excepcionalmente, descuento ≤ 15 % |
| neutro | Atención neutral | Conocer la experiencia | Solo respuesta informativa y pregunta de seguimiento. **Nunca descuentos** |
| desconocido / confianza < umbral | Revisión humana | No actuar a ciegas | Nada |

## Políticas
1. Entrada: texto; mínimo 5 y máximo 2.000 caracteres; no vacío ni solo espacios; debe contener letras.
2. Descuento (o reembolso parcial) máximo **15 %**. Una sola compensación económica por propuesta.
3. **Prohibido** el reembolso total automático, las noches/estadías gratis y cualquier beneficio fuera del catálogo.
4. El LLM no inventa ni aprueba beneficios: su propuesta se valida con código Python. Si incumple, se **rechaza**.
5. El mensaje al huésped no puede mencionar porcentajes distintos del validado ni presentar nada como "ya aplicado".
6. Umbral de confianza configurable (`UMBRAL_CONFIANZA`, **0,50** por defecto, según la validación cruzada de la Etapa 1).
   Por debajo: revisión humana o más información; no se activa compensación ni promoción.

## ¿Qué requiere aprobación humana?
- Todo beneficio económico (descuento/reembolso parcial): **gerencia**.
- Todo beneficio no monetario del catálogo (upgrade, late check-out, programa…): **recepción**.
- Solo las acciones informativas (encuesta, información, contacto) no requieren aprobación.
- Todo caso en revisión humana, propuesta bloqueada o error.

El resultado siempre trae `aplicado: false`; el agente nunca ejecuta un beneficio.
