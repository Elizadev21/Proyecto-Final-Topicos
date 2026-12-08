import React, { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './styles.css'

const CLASES = ['negativo', 'neutro', 'positivo']
const EJEMPLOS = [
  'Habitación sucia y personal grosero, no volvería nunca',
  'El hotel está bien, aunque el desayuno era normalito',
  'Excelente ubicación, trato amable y camas comodísimas',
]
// Secciones de la página (una sola página con scroll, como la plantilla iPortfolio)
const SECCIONES = [
  { id: 'inicio', titulo: 'Inicio', icono: 'casa' },
  { id: 'analizar', titulo: 'Analizar reseña', icono: 'mensaje' },
  { id: 'asistente', titulo: 'Asistente del hotel', icono: 'agente' },
  { id: 'metricas', titulo: 'Métricas', icono: 'grafico' },
  { id: 'funcionamiento', titulo: 'Cómo funciona', icono: 'info' },
]
const ENLACES = [
  { titulo: 'Repositorio en GitHub', href: 'https://github.com/Elizadev21/REPO-PRUEBA-TOPICOS', icono: 'github' },
  { titulo: 'Documentación de la API (Swagger)', href: '/docs', icono: 'codigo' },
  { titulo: 'Documentación de la API (ReDoc)', href: '/redoc', icono: 'libro' },
]
const PALABRAS_PORTADA = ['negativas', 'neutras', 'positivas']
// Debe coincidir con el punto de corte xl: de Tailwind (1280 px), donde el menú queda fijo
const ESCRITORIO = '(min-width: 1280px)'
const esEscritorio = () => window.matchMedia(ESCRITORIO).matches
// Se redondea sobre el valor en milésimas para evitar errores de coma flotante (0.7855 -> 78.6 %)
const porcentaje = (valor) => `${(Math.round(Number(valor) * 1000) / 10).toFixed(1)} %`

// Clases completas (no construidas por partes) para que Tailwind las detecte al compilar
const FONDO_CLASE = { negativo: 'bg-negativo', neutro: 'bg-neutro', positivo: 'bg-positivo' }
const TARJETA = 'rounded-lg bg-white p-6 shadow-[0_0_24px_rgba(4,11,20,0.08)]'
const NOTA = 'text-sm text-slate-500'

async function pedir(ruta, opciones) {
  let respuesta
  try { respuesta = await fetch(`/api${ruta}`, opciones) }
  catch { throw new Error('No se pudo conectar con la API.') }
  const datos = await respuesta.json().catch(() => ({}))
  if (respuesta.status === 422) throw new Error(typeof datos.detail === 'string' ? datos.detail : 'Revisa la reseña e inténtalo de nuevo.')
  if (!respuesta.ok) throw new Error(typeof datos.detail === 'string' ? datos.detail : 'La API no está disponible.')
  return datos
}

function Icono({ nombre, className = 'size-5' }) {
  const trazos = {
    menu: <path d="M4 6h16M4 12h16M4 18h16" />,
    cerrar: <path d="M6 6l12 12M18 6 6 18" />,
    casa: <><path d="M4 11 12 4l8 7" /><path d="M6 10v10h12V10" /></>,
    mensaje: <><path d="M4 5h16v11H9l-5 4z" /><path d="M8 9h8M8 12h5" /></>,
    grafico: <path d="M4 20h16M7 16v-5M12 16V6M17 16v-8" />,
    info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 8h.01" /></>,
    codigo: <path d="m8 8-4 4 4 4M16 8l4 4-4 4M13.5 5l-3 14" />,
    libro: <><path d="M5 4h10a4 4 0 0 1 4 4v12H9a4 4 0 0 1-4-4z" /><path d="M5 16a4 4 0 0 1 4-4h10" /></>,
    github: <path d="M9 19c-4 1.3-4-2-6-2.5m12 5v-3.4a3 3 0 0 0-.8-2.3c2.7-.3 5.6-1.3 5.6-6a4.7 4.7 0 0 0-1.3-3.2 4.3 4.3 0 0 0-.1-3.2s-1-.3-3.4 1.3a11.6 11.6 0 0 0-6 0C6.6 2.9 5.6 3.2 5.6 3.2a4.3 4.3 0 0 0-.1 3.2A4.7 4.7 0 0 0 4.2 9.6c0 4.6 2.9 5.7 5.6 6a3 3 0 0 0-.8 2.3V22" />,
    flecha: <path d="M12 5v14m-6-6 6 6 6-6" />,
    agente: <><rect x="5" y="8" width="14" height="10" rx="2" /><path d="M12 8V5M9 13h.01M15 13h.01M9 16h6" /></>,
  }
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{trazos[nombre]}</svg>
  )
}

/** Escribe y borra las palabras una a una, como el "I'm Developer|" de la plantilla. */
function useEscritura(palabras) {
  const [texto, setTexto] = useState('')
  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { setTexto(palabras[0]); return }
    let indice = 0, letras = 0, borrando = false, temporizador
    const paso = () => {
      const palabra = palabras[indice]
      letras += borrando ? -1 : 1
      setTexto(palabra.slice(0, letras))
      let espera = borrando ? 50 : 100
      if (!borrando && letras === palabra.length) { borrando = true; espera = 1800 }
      else if (borrando && letras === 0) { borrando = false; indice = (indice + 1) % palabras.length; espera = 400 }
      temporizador = setTimeout(paso, espera)
    }
    temporizador = setTimeout(paso, 600)
    return () => clearTimeout(temporizador)
  }, [palabras])
  return texto
}

/** Devuelve el id de la sección que ocupa el centro de la pantalla (para resaltar el menú). */
function useSeccionVisible(ids) {
  const [activa, setActiva] = useState(ids[0])
  useEffect(() => {
    const observador = new IntersectionObserver(
      (entradas) => entradas.forEach((e) => e.isIntersecting && setActiva(e.target.id)),
      { rootMargin: '-50% 0px -50% 0px' },
    )
    ids.forEach((id) => { const el = document.getElementById(id); if (el) observador.observe(el) })
    return () => observador.disconnect()
  }, [ids])
  return activa
}

function TituloSeccion({ children, descripcion }) {
  return (
    <div className="mb-8">
      <h2 className="relative pb-4 font-titulo text-3xl font-bold text-titulo after:absolute after:bottom-0 after:left-0 after:h-[3px] after:w-12 after:bg-acento">
        {children}
      </h2>
      {descripcion && <p className="mt-4 max-w-3xl text-slate-600">{descripcion}</p>}
    </div>
  )
}

function Seccion({ id, alterna, children }) {
  return (
    <section id={id} className={`scroll-mt-0 px-6 py-16 sm:px-10 lg:px-16 ${alterna ? 'bg-fondo-alt' : 'bg-white'}`}>
      <div className="mx-auto max-w-5xl">{children}</div>
    </section>
  )
}

function Barras({ probabilidades }) {
  return (
    <div className="space-y-4">
      {CLASES.map((c) => (
        <div key={c}>
          <div className="mb-1 flex justify-between font-menu text-sm font-medium uppercase tracking-wide text-titulo">
            <span>{c}</span><span className="tabular-nums">{porcentaje(probabilidades[c])}</span>
          </div>
          <div className="h-2.5 overflow-hidden bg-slate-200">
            <div className={`h-full transition-[width] duration-700 ${FONDO_CLASE[c]}`} style={{ width: `${probabilidades[c] * 100}%` }} />
          </div>
        </div>
      ))}
    </div>
  )
}

function Fichas({ items, tipo, vacio }) {
  if (!items.length) return <span className={NOTA}>{vacio}</span>
  const estilo = {
    quitada: 'border-slate-200 bg-slate-50 text-slate-400 line-through',
    raiz: 'border-acento/30 bg-acento/10 text-acento-oscuro',
  }[tipo] || 'border-slate-200 bg-slate-100 text-slate-700'
  return (
    <div className="flex flex-wrap gap-1.5">
      {items.map((t, i) => <span key={`${t}-${i}`} className={`rounded border px-2 py-0.5 font-mono text-sm ${estilo}`}>{t}</span>)}
    </div>
  )
}

function Preprocesamiento({ datos }) {
  const etapas = [
    ['Texto normalizado', 'Minúsculas, sin tildes, números, signos ni URLs.',
      <code key="n" className="font-mono text-sm break-words text-slate-700">{datos.normalizado || '—'}</code>],
    ['Tokens', 'Palabras separadas (se descartan las de una letra).', <Fichas key="t" items={datos.tokens} vacio="Sin tokens" />],
    ['Stop words eliminadas', 'Palabras funcionales; se conservan negaciones como «no».',
      <Fichas key="s" items={datos.stopwords_eliminadas} tipo="quitada" vacio="Ninguna" />],
    ['Raíces (stemming)', 'Lo que recibe el TF-IDF del modelo.', <Fichas key="r" items={datos.raices} tipo="raiz" vacio="Sin raíces" />],
  ]
  return (
    <div className={`${TARJETA} mt-6`}>
      <h3 className="mb-5 font-titulo text-xl font-bold text-titulo">Preprocesamiento paso a paso</h3>
      {/* Línea de tiempo vertical, como la sección "Resume" de la plantilla */}
      <ol className="border-l-2 border-acento">
        {etapas.map(([titulo, ayuda, contenido]) => (
          <li key={titulo} className="relative pb-6 pl-6 last:pb-0 before:absolute before:top-1 before:-left-[9px] before:size-4 before:rounded-full before:border-2 before:border-acento before:bg-white">
            <p className="font-titulo font-bold text-titulo uppercase">{titulo}</p>
            <p className={`${NOTA} mb-2 italic`}>{ayuda}</p>
            {contenido}
          </li>
        ))}
      </ol>
    </div>
  )
}

function Analizar() {
  const [texto, setTexto] = useState('')
  const [resultado, setResultado] = useState(null)
  const [error, setError] = useState('')
  const [ocupado, setOcupado] = useState(false)

  async function analizar(evento) {
    evento.preventDefault()
    if (!texto.trim()) { setError('Escribe una reseña antes de analizar.'); return }
    setOcupado(true); setError(''); setResultado(null)
    try {
      setResultado(await pedir('/predecir', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ texto }),
      }))
    } catch (e) { setError(e.message) }
    finally { setOcupado(false) }
  }

  return (
    <>
      <form className={TARJETA} onSubmit={analizar}>
        <label htmlFor="resena" className="mb-2 block font-medium text-titulo">Reseña</label>
        <textarea id="resena" rows={5} maxLength={5000} value={texto}
          placeholder="Por ejemplo: La habitación era amplia y el personal muy atento."
          onChange={(e) => setTexto(e.target.value)}
          className="w-full resize-y rounded-md border border-slate-300 p-3 placeholder:text-slate-400 focus:border-acento focus:ring-2 focus:ring-acento/25 focus:outline-none" />
        <div className="mt-1 text-right text-xs text-slate-400">{texto.length}/5000</div>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <span className={NOTA}>Probar con:</span>
          {EJEMPLOS.map((ej) => (
            <button type="button" key={ej} onClick={() => setTexto(ej)}
              className="rounded-full border border-slate-200 bg-fondo-alt px-3 py-1 text-left text-sm text-slate-700 transition-colors hover:border-acento hover:text-acento">{ej}</button>
          ))}
        </div>
        <div className="mt-5 flex gap-2">
          <button disabled={ocupado}
            className="rounded-full bg-acento px-7 py-2.5 font-menu font-medium text-white transition-colors hover:bg-acento-oscuro focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-acento disabled:cursor-wait disabled:opacity-60">
            {ocupado ? 'Analizando…' : 'Analizar reseña'}
          </button>
          {texto && (
            <button type="button" onClick={() => { setTexto(''); setResultado(null); setError('') }}
              className="rounded-full border border-slate-300 px-6 py-2.5 font-menu text-slate-600 hover:border-acento hover:text-acento">Limpiar</button>
          )}
        </div>
        {error && <p role="alert" className="mt-3 text-sm text-negativo">{error}</p>}
      </form>

      {resultado && (
        <div className={`${TARJETA} mt-6`} aria-live="polite">
          {resultado.sentimiento ? (
            <>
              <h3 className="mb-5 flex items-center gap-3 font-titulo text-xl font-bold text-titulo">
                Resultado
                <span className={`rounded-full px-4 py-0.5 font-menu text-base font-medium text-white capitalize ${FONDO_CLASE[resultado.sentimiento]}`}>{resultado.sentimiento}</span>
              </h3>
              <Barras probabilidades={resultado.probabilidades} />
              <p className={`${NOTA} mt-5`}>Las probabilidades son estimaciones del modelo, no una certeza.</p>
            </>
          ) : (
            <>
              <h3 className="mb-3 font-titulo text-xl font-bold text-titulo">Sin clasificar</h3>
              <p className="rounded-md border border-amber-200 bg-amber-50 p-3 text-amber-900">{resultado.aviso}</p>
            </>
          )}
        </div>
      )}
      {resultado && <Preprocesamiento datos={resultado.preprocesamiento} />}
    </>
  )
}

// ---------------------------------------------------------------------------
// Asistente de compensaciones y fidelización (agente_hoteles) — Etapa 7
// ---------------------------------------------------------------------------
const EJEMPLOS_AGENTE = [
  ['Negativa', 'La habitación estaba sucia, el baño tenía mal olor y nadie solucionó mi problema'],
  ['Positiva', 'La atención fue excelente y el desayuno delicioso'],
  ['Neutra', 'El hotel está bien ubicado y el servicio fue normal'],
  ['Mixta (confianza baja)', 'El personal fue amable pero la habitación estaba sucia'],
  ['Incompleta (pide datos)', 'Fue horrible'],
  ['Fuera de alcance', '¿Cuál es la capital de Francia?'],
  ['Inválida (muy corta)', 'hola'],
]
// [clase de fondo, etiqueta] — clases completas para que Tailwind las detecte
const ESTADOS_AGENTE = {
  completado: ['bg-positivo', 'Propuesta lista'],
  revision_humana: ['bg-neutro', 'Revisión humana'],
  propuesta_rechazada: ['bg-negativo', 'Propuesta bloqueada'],
  entrada_rechazada: ['bg-slate-500', 'Entrada rechazada'],
  pide_informacion: ['bg-neutro', 'Pide más información'],
  fuera_de_alcance: ['bg-slate-500', 'Fuera de alcance'],
  error_servicio_prediccion: ['bg-negativo', 'Error del modelo ML'],
  error_servicio_llm: ['bg-negativo', 'Error del LLM'],
  error_interno: ['bg-negativo', 'Error interno'],
}
const RUTAS_AGENTE = {
  recuperacion: 'Recuperación', fidelizacion: 'Fidelización',
  atencion_neutral: 'Atención neutral', revision_humana: 'Revisión humana',
}
const INTENCIONES_AGENTE = { resena: 'reseña', falta_informacion: 'falta información', fuera_de_alcance: 'fuera de alcance' }
const ACCIONES_AGENTE = { analizar: 'analizar con el modelo', pedir_datos: 'pedir datos', responder: 'responder', proponer: 'proponer' }
const MAX_RESENA_AGENTE = 2000

function PasoAgente({ numero, titulo, estado, children }) {
  const color = { ok: 'border-positivo bg-positivo text-white', error: 'border-negativo bg-negativo text-white',
    omitido: 'border-slate-300 bg-white text-slate-400' }[estado]
  return (
    <li className="relative pb-6 pl-10 last:pb-0">
      <span className={`absolute top-0 left-0 grid size-7 place-items-center rounded-full border-2 font-menu text-sm font-medium ${color}`}>
        {estado === 'ok' ? '✓' : estado === 'error' ? '!' : numero}
      </span>
      <p className={`font-titulo font-bold uppercase ${estado === 'omitido' ? 'text-slate-400' : 'text-titulo'}`}>{titulo}</p>
      <div className="mt-1 text-sm text-slate-600">{children}</div>
    </li>
  )
}

function BarraConfianza({ valor, umbral }) {
  return (
    <div className="mt-2 max-w-md">
      <div className="relative h-2.5 bg-slate-200">
        <div className="h-full bg-acento transition-[width] duration-700" style={{ width: `${valor * 100}%` }} />
        <div className="absolute inset-y-[-3px] w-0.5 bg-titulo" style={{ left: `${umbral * 100}%` }} title={`Umbral ${porcentaje(umbral)}`} />
      </div>
      <p className={`${NOTA} mt-1`}>Confianza {porcentaje(valor)} · la línea marca el umbral ({porcentaje(umbral)})</p>
    </div>
  )
}

function ResultadoAgente({ r }) {
  const [fondo, etiquetaEstado] = ESTADOS_AGENTE[r.estado] || ['bg-slate-500', r.estado]
  const s = r.sentimiento
  const pasoModelo = r.herramientas_ejecutadas.length > 0
  const falloModelo = r.estado === 'error_servicio_prediccion'
  const pasos = [
    ['Validación de la entrada', r.entrada.valida === false ? 'error' : 'ok',
      r.entrada.valida === false ? r.entrada.motivo_rechazo : `Texto válido (${r.entrada.longitud} caracteres).`],
    ['Decisión del LLM', r.decisiones.length ? 'ok' : (r.estado === 'error_servicio_llm' ? 'error' : 'omitido'),
      r.decisiones.length ? (
        <ul className="space-y-1">
          {r.decisiones.map((d) => (
            <li key={d.fase}>
              <span className="text-slate-400">{d.fase === 'entrada' ? 'Según la solicitud: ' : 'Según el resultado de la herramienta: '}</span>
              {d.intencion && <>intención <strong>{INTENCIONES_AGENTE[d.intencion] || d.intencion}</strong> → </>}
              acción <strong>{ACCIONES_AGENTE[d.accion] || d.accion}</strong>
              {d.corregida && <span className="text-amber-800"> · corregida por las reglas (el LLM eligió «{ACCIONES_AGENTE[d.accion_llm] || d.accion_llm}»)</span>}
              {d.razon && <span className={`${NOTA} block`}>{d.razon}</span>}
            </li>
          ))}
        </ul>
      ) : (r.estado === 'error_servicio_llm' ? r.errores.join(' · ') : 'El LLM no llegó a decidir.')],
    ['Tool Use · modelo de sentimiento', falloModelo ? 'error' : pasoModelo ? 'ok' : 'omitido',
      falloModelo ? r.errores.join(' · ')
        : s ? (
          <>
            <span className={`rounded-full px-3 py-0.5 font-menu text-sm font-medium text-white capitalize ${FONDO_CLASE[s.etiqueta] || 'bg-slate-500'}`}>{s.etiqueta}</span>
            {s.confianza != null && <BarraConfianza valor={s.confianza} umbral={r.umbral_confianza} />}
            {s.aviso && <p className="mt-2 text-amber-800">{s.aviso}</p>}
          </>
        ) : 'No se ejecutó el modelo (la decisión del LLM no lo requería).'],
    ['Router', r.ruta ? (r.ruta === 'revision_humana' ? 'error' : 'ok') : 'omitido',
      r.ruta ? (r.ruta === 'revision_humana'
        ? 'Confianza insuficiente o sentimiento desconocido: no se activa ninguna acción comercial.'
        : <>Ruta <strong>{RUTAS_AGENTE[r.ruta]}</strong> · {r.especialista}</>) : 'Sin ruta.'],
    ['Prompt Chaining', r.motivo ? 'ok' : (r.estado === 'error_servicio_llm' ? 'error' : 'omitido'),
      r.motivo ? (
        <>
          <p><strong>Paso 1 · motivo:</strong> {r.motivo.motivo_principal} <span className="text-slate-400">({r.motivo.categoria})</span></p>
          {r.motivo.aspectos.length > 1 && <p className={NOTA}>Aspectos: {r.motivo.aspectos.join(', ')}</p>}
          <p className="mt-1"><strong>Paso 2 · propuesta</strong> generada con ese motivo (abajo).</p>
        </>
      ) : (r.estado === 'error_servicio_llm' ? r.errores.join(' · ') : 'No se ejecutó.')],
    ['Políticas comerciales (código Python)',
      r.politicas.propuesta_valida === true ? 'ok' : r.politicas.propuesta_valida === false ? 'error' : 'omitido',
      r.politicas.propuesta_valida === false ? (
        <ul className="list-disc pl-5 text-negativo">{r.politicas.violaciones.map((v) => <li key={v}>{v}</li>)}</ul>
      ) : r.politicas.propuesta_valida ? `Cumple las políticas (descuento máximo ${r.politicas.descuento_maximo}%).`
        : 'No se evaluó ninguna propuesta.'],
  ]
  return (
    <div className={`${TARJETA} mt-6`} aria-live="polite">
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <h3 className="font-titulo text-xl font-bold text-titulo">Resultado del agente</h3>
        <span className={`rounded-full px-4 py-0.5 font-menu text-base font-medium text-white ${fondo}`}>{etiquetaEstado}</span>
        {r.requiere_revision_humana && <span className="rounded-full border border-amber-300 bg-amber-50 px-3 py-0.5 font-menu text-sm text-amber-900">Requiere persona autorizada</span>}
      </div>
      <p className="mb-6 rounded-md border border-slate-200 bg-fondo-alt p-3 text-slate-700">{r.mensaje}</p>

      <ol className="mb-6 border-l-2 border-slate-200 ml-3.5">
        {pasos.map(([titulo, estado, contenido], i) => (
          <PasoAgente key={titulo} numero={i + 1} titulo={titulo} estado={estado}>{contenido}</PasoAgente>
        ))}
      </ol>

      {r.pregunta && (
        <div className="mb-4 rounded-lg border border-neutro/40 bg-neutro/5 p-5">
          <h4 className="font-titulo text-lg font-bold text-titulo">Pregunta sugerida para el huésped</h4>
          <blockquote className="mt-2 border-l-4 border-neutro bg-white p-3 text-slate-700 italic">{r.pregunta}</blockquote>
        </div>
      )}

      {r.propuesta && (
        <div className="rounded-lg border border-acento/30 bg-acento/5 p-5">
          <h4 className="font-titulo text-lg font-bold text-titulo">Propuesta comercial</h4>
          {r.propuesta.beneficios.length > 0 ? (
            <ul className="mt-3 space-y-2">
              {r.propuesta.beneficios.map((b, i) => (
                <li key={`${b.codigo || b.tipo}-${i}`} className="flex flex-wrap items-center gap-2 text-slate-700">
                  <span className={`rounded px-2 py-0.5 font-menu text-xs font-medium text-white ${b.monetario ? 'bg-neutro' : 'bg-acento'}`}>{b.monetario ? 'Económico' : 'No monetario'}</span>
                  {b.descripcion}
                  {b.requiere_aprobacion && <span className="text-xs text-amber-800">· pendiente de aprobación</span>}
                </li>
              ))}
            </ul>
          ) : <p className={`${NOTA} mt-2`}>Sin beneficios: respuesta informativa.</p>}
          <p className="mt-4 font-menu text-sm font-medium text-titulo">Mensaje sugerido para el huésped</p>
          <blockquote className="mt-1 border-l-4 border-acento bg-white p-3 text-slate-700 italic">{r.propuesta.mensaje_al_huesped}</blockquote>
          {r.propuesta.pregunta_seguimiento && <p className="mt-3 text-sm text-slate-700"><strong>Pregunta de seguimiento:</strong> {r.propuesta.pregunta_seguimiento}</p>}
          <p className={`${NOTA} mt-4`}>
            {r.politicas.requiere_aprobacion_humana
              ? `Ningún beneficio se ha aplicado: requiere la autorización de ${r.politicas.nivel_aprobacion}.`
              : 'Esta respuesta no compromete beneficios del hotel.'}
          </p>
        </div>
      )}

      {r.propuesta_bloqueada && (
        <div className="rounded-lg border border-negativo/40 bg-negativo/5 p-5">
          <h4 className="font-titulo text-lg font-bold text-negativo">Propuesta del LLM bloqueada (no autorizada)</h4>
          <p className={`${NOTA} mt-1`}>Se muestra solo para que la revise una persona; el huésped no la recibe.</p>
          <pre className="mt-3 overflow-x-auto rounded bg-white p-3 text-xs text-slate-700">{JSON.stringify(r.propuesta_bloqueada, null, 2)}</pre>
        </div>
      )}

      <dl className="mt-6 flex flex-wrap gap-x-8 gap-y-1 text-xs text-slate-500">
        <div><dt className="inline font-medium">Ejecución: </dt><dd className="inline font-mono">{r.id_ejecucion}</dd></div>
        <div><dt className="inline font-medium">Herramientas: </dt><dd className="inline">{r.herramientas_ejecutadas.map((h) => `${h.nombre} (${h.ok ? 'ok' : 'falló'}, ${h.duracion_ms} ms)`).join(', ') || 'ninguna'}</dd></div>
        <div><dt className="inline font-medium">LLM: </dt><dd className="inline">{r.llm || '—'}</dd></div>
        <div><dt className="inline font-medium">Duración: </dt><dd className="inline">{r.duracion_ms} ms</dd></div>
      </dl>
    </div>
  )
}

function RegistroAgente({ recarga }) {
  const [abierto, setAbierto] = useState(false)
  const [registros, setRegistros] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    if (!abierto) return
    pedir('/agente/registros?limite=14').then((d) => { setRegistros(d.registros); setError('') }).catch((e) => setError(e.message))
  }, [abierto, recarga])
  return (
    <div className={`${TARJETA} mt-6`}>
      <button type="button" onClick={() => setAbierto(!abierto)} aria-expanded={abierto}
        className="font-titulo text-lg font-bold text-titulo hover:text-acento">
        {abierto ? '▾' : '▸'} Registro de ejecución (logs/ejecucion.jsonl)
      </button>
      {abierto && (
        <div className="mt-4 overflow-x-auto">
          {error && <p className="text-negativo">{error}</p>}
          {!error && registros && registros.length === 0 && <p className={NOTA}>Aún no hay eventos registrados.</p>}
          {registros && registros.length > 0 && (
            <table className="w-full text-left font-mono text-xs">
              <thead><tr className="border-b-2 border-acento text-titulo"><th className="py-1 pr-3">Hora (UTC)</th><th className="pr-3">Ejecución</th><th className="pr-3">Evento</th><th>Detalle</th></tr></thead>
              <tbody className="divide-y divide-slate-100">
                {registros.map((e, i) => {
                  const { fecha, id_ejecucion: id, evento, ...resto } = e
                  return (
                    <tr key={`${fecha}-${i}`} className="align-top">
                      <td className="py-1 pr-3 whitespace-nowrap">{String(fecha).slice(11, 23)}</td>
                      <td className="pr-3">{id}</td>
                      <td className="pr-3 font-medium text-titulo">{evento}</td>
                      <td className="max-w-md truncate text-slate-500" title={JSON.stringify(resto)}>{JSON.stringify(resto)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </div>
      )}
    </div>
  )
}

function Asistente() {
  const [texto, setTexto] = useState('')
  const [resultado, setResultado] = useState(null)
  const [error, setError] = useState('')
  const [ocupado, setOcupado] = useState(false)
  const [recarga, setRecarga] = useState(0)
  const [llm, setLlm] = useState(null)

  useEffect(() => {
    pedir('/agente/llm').then(setLlm).catch(() => setLlm(null))
  }, [recarga])

  async function ejecutar(evento) {
    evento.preventDefault()
    // No se bloquea el envío de textos inválidos: así se demuestra que el agente los rechaza y lo registra.
    setOcupado(true); setError(''); setResultado(null)
    try {
      setResultado(await pedir('/agente', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ texto }),
      }))
      setRecarga((n) => n + 1)
    } catch (e) { setError(e.message) }
    finally { setOcupado(false) }
  }

  return (
    <>
      <form className={TARJETA} onSubmit={ejecutar}>
        {llm && (
          <p className={`mb-4 rounded-md border px-3 py-2 text-sm ${llm.disponible ? 'border-positivo/40 bg-positivo/5 text-slate-700' : 'border-negativo/40 bg-negativo/5 text-negativo'}`}>
            Modelo de lenguaje (LLM): <strong>{llm.proveedor}{llm.modelo ? ` · ${llm.modelo}` : ''}</strong>
            {' '}— {llm.disponible ? '✓ disponible' : '✗ no disponible'}
            {!llm.real && <span className="text-amber-800"> · simulado por reglas, no es un LLM real</span>}
            {!llm.disponible && <span className="block">{llm.detalle}</span>}
          </p>
        )}
        <label htmlFor="resena-agente" className="mb-2 block font-medium text-titulo">Reseña del huésped</label>
        <textarea id="resena-agente" rows={5} value={texto}
          placeholder="Pega aquí la reseña de un huésped (entre 5 y 2.000 caracteres)."
          onChange={(e) => setTexto(e.target.value)}
          className="w-full resize-y rounded-md border border-slate-300 p-3 placeholder:text-slate-400 focus:border-acento focus:ring-2 focus:ring-acento/25 focus:outline-none" />
        <div className={`mt-1 text-right text-xs ${texto.length > MAX_RESENA_AGENTE ? 'text-negativo' : 'text-slate-400'}`}>{texto.length}/{MAX_RESENA_AGENTE}</div>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <span className={NOTA}>Probar con:</span>
          {EJEMPLOS_AGENTE.map(([titulo, ej]) => (
            <button type="button" key={titulo} onClick={() => setTexto(ej)} title={ej}
              className="rounded-full border border-slate-200 bg-fondo-alt px-3 py-1 text-sm text-slate-700 transition-colors hover:border-acento hover:text-acento">{titulo}</button>
          ))}
        </div>
        <div className="mt-5 flex gap-2">
          <button disabled={ocupado}
            className="rounded-full bg-acento px-7 py-2.5 font-menu font-medium text-white transition-colors hover:bg-acento-oscuro focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-acento disabled:cursor-wait disabled:opacity-60">
            {ocupado ? 'Ejecutando el agente…' : 'Ejecutar agente'}
          </button>
          {texto && (
            <button type="button" onClick={() => { setTexto(''); setResultado(null); setError('') }}
              className="rounded-full border border-slate-300 px-6 py-2.5 font-menu text-slate-600 hover:border-acento hover:text-acento">Limpiar</button>
          )}
        </div>
        {error && <p role="alert" className="mt-3 text-sm text-negativo">{error}</p>}
        <p className={`${NOTA} mt-4`}>El agente solo <strong>propone</strong>: no emite descuentos ni reembolsos. Toda propuesta con beneficios queda pendiente de la autorización de una persona.</p>
      </form>
      {resultado && <ResultadoAgente r={resultado} />}
      <RegistroAgente recarga={recarga} />
    </>
  )
}

function Metricas({ metricas, error }) {
  if (error) return <div className={TARJETA}><p className="text-negativo">{error}</p></div>
  if (!metricas) return <div className={TARJETA}><p className={NOTA}>Cargando métricas…</p></div>
  const { prueba, validacion_cruzada: cv, modelo_en_produccion: nombre } = metricas
  const cifras = [
    ['Exactitud', porcentaje(prueba.accuracy)],
    ['F1 macro', prueba.f1_macro.toFixed(3)],
    ...CLASES.map((c) => [`F1 ${c}`, prueba.por_clase[c]['f1-score'].toFixed(2)]),
  ]
  return (
    <>
      <p className="mb-4 font-menu text-sm text-slate-600">
        Modelo en producción: <strong className="text-titulo">{nombre}</strong> · evaluación única en el conjunto de prueba (359 reseñas)
      </p>
      {/* Contadores grandes, como la sección "Facts" de la plantilla */}
      <dl className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
        {cifras.map(([etiqueta, valor]) => (
          <div key={etiqueta} className={`${TARJETA} flex flex-col items-center p-5 text-center`}>
            <dd className="font-titulo text-3xl font-bold text-titulo tabular-nums">{valor}</dd>
            <dt className="mt-1 font-menu text-sm text-slate-500">{etiqueta}</dt>
          </div>
        ))}
      </dl>
      <div className={`${TARJETA} mt-6`}>
        <h3 className="font-titulo text-xl font-bold text-titulo">Comparación de modelos</h3>
        <p className={`${NOTA} mt-1`}>Validación cruzada estratificada de 5 particiones, solo con el conjunto de entrenamiento.</p>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b-2 border-acento text-left font-menu text-titulo">
                <th className="py-2 pr-4 font-medium">Modelo</th>
                <th className="px-2 py-2 text-right font-medium">Exactitud</th>
                <th className="px-2 py-2 text-right font-medium">F1 macro</th>
                <th className="py-2 pl-2 text-right font-medium">F1 neutro</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {cv.map((fila) => {
                const elegido = fila.Modelo === nombre
                return (
                  <tr key={fila.Modelo} className={elegido ? 'bg-acento/5 font-semibold text-titulo' : ''}>
                    <td className="py-3 pr-4 whitespace-nowrap">{fila.Modelo}{elegido && <span className="ml-2 rounded-full bg-acento px-2 py-0.5 text-xs font-medium text-white">en producción</span>}</td>
                    <td className="px-2 py-3 text-right tabular-nums">{fila.Accuracy.toFixed(3)}</td>
                    <td className="px-2 py-3 text-right tabular-nums">{fila['F1 macro'].toFixed(3)}</td>
                    <td className="py-3 pl-2 text-right tabular-nums">{fila['F1 neutro'].toFixed(3)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>
    </>
  )
}

function Funcionamiento() {
  const pasos = [
    ['Normalización', 'Minúsculas, sin tildes (se conserva la ñ), sin URLs, números ni signos; alargamientos reducidos («buenooo» → «bueno»).', 'mensaje'],
    ['Palabras vacías', 'Se quitan artículos, preposiciones y pronombres, pero se conservan negaciones e intensificadores («no», «nunca», «muy», «poco»).', 'cerrar'],
    ['Stemming', 'Cada palabra se reduce a su raíz con el algoritmo Snowball («recomiendo» → «recom»), para que distintas formas cuenten como la misma.', 'codigo'],
    ['TF-IDF', 'Cada reseña se convierte en un vector con el peso de cada raíz en la reseña frente al resto del corpus.', 'grafico'],
    ['Clasificación', 'Una regresión logística con pesos por clase estima la probabilidad de negativo, neutro y positivo.', 'info'],
    ['Datos', 'Corpus COAH (SINAI, Universidad de Jaén): 1.792 reseñas sin duplicados; 1.433 para entrenar y 359 para la prueba final. Etiqueta por estrellas: 1–2 negativo, 3 neutro, 4–5 positivo.', 'libro'],
  ]
  return (
    <>
      {/* Tarjetas con icono, como la sección "Services" de la plantilla */}
      <div className="grid gap-6 md:grid-cols-2 lg:grid-cols-3">
        {pasos.map(([titulo, detalle, icono]) => (
          <div key={titulo} className="group flex gap-4">
            <span className="grid size-14 shrink-0 place-items-center rounded-full bg-acento text-white ring-4 ring-acento/20 transition-colors group-hover:bg-white group-hover:text-acento group-hover:ring-acento">
              <Icono nombre={icono} className="size-6" />
            </span>
            <div>
              <h3 className="font-titulo text-lg font-bold text-titulo">{titulo}</h3>
              <p className="mt-1 text-sm leading-relaxed text-slate-600">{detalle}</p>
            </div>
          </div>
        ))}
      </div>
      <p className={`${NOTA} mt-8`}>Limitación: la clase neutra es la más difícil; en la revisión manual del equipo coincidió solo en un 80 % de los casos.</p>
    </>
  )
}

function Portada({ apiActiva }) {
  const palabra = useEscritura(PALABRAS_PORTADA)
  const estado = apiActiva === null ? ['bg-slate-400', 'Conectando con la API…']
    : apiActiva ? ['bg-positivo', 'API activa'] : ['bg-negativo', 'API sin conexión']
  return (
    // Si existe frontend/public/portada-suite.jpg se usa como fondo; si no, queda el degradado
    <section id="inicio" className="relative flex min-h-screen items-center bg-lateral bg-cover bg-center px-6 sm:px-10 lg:px-24"
      style={{ backgroundImage: "linear-gradient(rgba(4,11,20,.62), rgba(4,11,20,.62)), url('/portada-suite.jpg'), radial-gradient(circle at 75% 30%, rgba(20,157,221,.45), transparent 55%), radial-gradient(circle at 20% 85%, rgba(47,148,97,.25), transparent 50%), linear-gradient(135deg, #0b1d33, #040b14)" }}>
      <div className="max-w-3xl text-white">
        <h1 className="font-titulo text-4xl font-bold leading-tight sm:text-6xl">Sentimiento de reseñas de hoteles</h1>
        <p className="mt-5 text-xl sm:text-2xl">
          Detecto reseñas <span className="border-b-2 border-acento pb-0.5">{palabra}</span>
          <span className="cursor-escritura ml-0.5 border-r-2 border-white" aria-hidden="true">&nbsp;</span>
        </p>
        <p className="mt-6 max-w-xl text-white/75">Procesamiento de lenguaje natural y machine learning sobre 1.792 reseñas reales en español.</p>
        <div className="mt-10 flex flex-wrap items-center gap-6">
          <a href="#analizar" className="inline-flex items-center gap-2 rounded-full bg-acento px-7 py-3 font-menu font-medium text-white transition-colors hover:bg-acento-oscuro">
            Analizar una reseña <Icono nombre="flecha" className="size-4" />
          </a>
          <a href="#asistente" className="inline-flex items-center gap-2 rounded-full border border-white/70 px-7 py-3 font-menu font-medium text-white transition-colors hover:bg-white hover:text-lateral">
            Probar el asistente del hotel
          </a>
          <span className="flex items-center gap-2 font-menu text-sm text-white/80">
            <span className={`size-2.5 rounded-full ${estado[0]}`} />{estado[1]}
          </span>
        </div>
      </div>
    </section>
  )
}

function App() {
  const [menuAbierto, setMenuAbierto] = useState(false)
  const [apiActiva, setApiActiva] = useState(null)
  const [metricas, setMetricas] = useState(null)
  const [errorMetricas, setErrorMetricas] = useState('')
  const activa = useSeccionVisible(SECCIONES.map((s) => s.id))

  useEffect(() => {
    pedir('/salud').then(() => setApiActiva(true)).catch(() => setApiActiva(false))
    pedir('/metricas').then(setMetricas).catch((e) => setErrorMetricas(e.message))
  }, [])

  useEffect(() => {
    const cerrarConEscape = (e) => { if (e.key === 'Escape') setMenuAbierto(false) }
    window.addEventListener('keydown', cerrarConEscape)
    return () => window.removeEventListener('keydown', cerrarConEscape)
  }, [])

  const cerrarEnMovil = () => { if (!esEscritorio()) setMenuAbierto(false) }

  return (
    <div className="min-h-screen bg-white font-sans text-slate-700 antialiased">
      {/* Botón flotante de hamburguesa (solo en pantallas pequeñas, como en la plantilla) */}
      <button aria-label={menuAbierto ? 'Cerrar menú' : 'Abrir menú'} aria-expanded={menuAbierto} aria-controls="menu-lateral"
        onClick={() => setMenuAbierto(!menuAbierto)}
        className="fixed top-4 right-4 z-50 grid size-11 place-items-center rounded-full bg-acento text-white shadow-lg transition-colors hover:bg-acento-oscuro xl:hidden">
        <Icono nombre={menuAbierto ? 'cerrar' : 'menu'} className="size-6" />
      </button>

      <header id="menu-lateral"
        className={`fixed inset-y-0 left-0 z-40 flex w-[300px] flex-col overflow-y-auto bg-lateral px-4 py-6 transition-transform duration-300 xl:translate-x-0 ${menuAbierto ? 'translate-x-0' : '-translate-x-full'}`}>
        <div className="flex flex-col items-center">
          <img src="/icono-5estrellas.jpg" alt="Cinco estrellas doradas sobre un arco" width="120" height="120"
            className="size-[120px] rounded-full border-8 border-lateral-borde object-cover" />
          <p className="mt-4 text-center font-titulo text-2xl font-bold text-white">Sentimiento</p>
          <p className="font-menu text-sm text-lateral-texto">Reseñas de hoteles</p>
          <div className="mt-5 flex gap-2">
            {ENLACES.map((e) => (
              <a key={e.href} href={e.href} target="_blank" rel="noreferrer" title={e.titulo} aria-label={e.titulo}
                className="grid size-9 place-items-center rounded-full bg-lateral-suave text-white transition-colors hover:bg-acento">
                <Icono nombre={e.icono} className="size-[18px]" />
              </a>
            ))}
          </div>
        </div>
        <nav className="mt-8">
          <ul className="space-y-1">
            {SECCIONES.map((s) => {
              const actual = s.id === activa
              return (
                <li key={s.id}>
                  <a href={`#${s.id}`} onClick={cerrarEnMovil} aria-current={actual ? 'location' : undefined}
                    className={`group flex items-center gap-3 px-3 py-3 font-menu text-[15px] transition-colors ${actual ? 'text-white' : 'text-lateral-texto hover:text-white'}`}>
                    <Icono nombre={s.icono} className={`size-6 transition-colors ${actual ? 'text-acento' : 'text-lateral-texto group-hover:text-acento'}`} />
                    {s.titulo}
                  </a>
                </li>
              )
            })}
          </ul>
        </nav>
        <p className="mt-auto pt-8 text-center font-menu text-xs text-lateral-texto/70">Tópicos Avanzados de Programación · UAGRM</p>
      </header>
      <div onClick={() => setMenuAbierto(false)} aria-hidden="true"
        className={`fixed inset-0 z-30 bg-lateral/60 backdrop-blur-sm xl:hidden ${menuAbierto ? 'block' : 'hidden'}`} />

      <main className="xl:ml-[300px]">
        <Portada apiActiva={apiActiva} />
        <Seccion id="analizar">
          <TituloSeccion descripcion="Escribe una reseña de hotel en español. El modelo estima si es negativa, neutra o positiva y muestra cómo procesó el texto.">Analizar reseña</TituloSeccion>
          <Analizar />
        </Seccion>
        <Seccion id="asistente" alterna>
          <TituloSeccion descripcion="Agente de compensaciones y fidelización: clasifica la reseña con el modelo, elige una ruta (recuperación, fidelización o atención neutral), identifica el motivo y propone una acción que respeta las políticas del hotel.">Asistente de compensaciones y fidelización</TituloSeccion>
          <Asistente />
        </Seccion>
        <Seccion id="metricas">
          <TituloSeccion descripcion="Rendimiento del modelo en producción y comparación con el otro modelo candidato y la línea base.">Métricas del modelo</TituloSeccion>
          <Metricas metricas={metricas} error={errorMetricas} />
        </Seccion>
        <Seccion id="funcionamiento" alterna>
          <TituloSeccion descripcion="El mismo pipeline de NLP se usa para entrenar el modelo y para responder cada consulta.">Cómo funciona</TituloSeccion>
          <Funcionamiento />
        </Seccion>
        <footer className="bg-fondo-alt px-6 py-6 text-center font-menu text-sm text-slate-500">
          Proyecto integrador · Tópicos Avanzados de Programación · UAGRM
        </footer>
      </main>
    </div>
  )
}

createRoot(document.getElementById('root')).render(<App />)
