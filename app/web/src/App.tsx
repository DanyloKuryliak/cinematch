import { AnimatePresence, motion, useScroll, useSpring } from 'motion/react'
import { useCallback, useEffect, useRef, useState } from 'react'
import {
  api, type CompareResult, type Filters, type Meta, type Metrics, type ModelId, type Movie,
  type Persona, type RecItem, type RecResult,
} from './api'
import Backstage from './components/Backstage'
import BoxOffice from './components/BoxOffice'
import Compare from './components/Compare'
import Hero from './components/Hero'
import Projector from './components/Projector'
import Screen from './components/Screen'
import Favourites from './components/Favourites'
import HowItWorks from './components/HowItWorks'
import TicketModal from './components/TicketModal'

const MAX_SEATS = 5
const NO_FILTERS: Filters = { genres: [], year_from: null, year_to: null, hidden_gems: false }

function Act({ id, no, title, sub, children }: { id: string; no: string; title: string; sub: string; children: React.ReactNode }) {
  return (
    <section className="act" id={id}>
      <motion.header className="act-head" initial={{ opacity: 0, y: 30 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, margin: '-80px' }} transition={{ duration: 0.7 }}>
        <span className="act-no">{no}</span>
        <h2 className="act-title">{title}</h2>
        <p className="act-sub">{sub}</p>
      </motion.header>
      {children}
    </section>
  )
}

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [bootError, setBootError] = useState(false)
  const [picked, setPicked] = useState<Movie[]>([])
  const [model, setModel] = useState<ModelId>('als')
  const [lambda, setLambda] = useState(0.5)
  const [filters, setFilters] = useState<Filters>(NO_FILTERS)
  const [result, setResult] = useState<RecResult | null>(null)
  const [compare, setCompare] = useState<CompareResult | null>(null)
  const [running, setRunning] = useState(false)
  const [runError, setRunError] = useState<string | null>(null)
  const [open, setOpen] = useState<{ item: RecItem; model: ModelId } | null>(null)
  const [posters, setPosters] = useState<Record<number, string | null>>({})
  const [scrolled, setScrolled] = useState(false)
  const screenRef = useRef<HTMLDivElement>(null)
  const compareRef = useRef<HTMLDivElement>(null)
  const { scrollYProgress } = useScroll()
  const progress = useSpring(scrollYProgress, { stiffness: 120, damping: 30 })

  useEffect(() => {
    api.meta().then((m) => { setMeta(m); if (m.mmr_lambda != null) setLambda(m.mmr_lambda) }).catch(() => setBootError(true))
    api.metrics().then(setMetrics).catch(() => {})
    localStorage.removeItem('cinematch.picked.v1')   // forget picks saved by older versions
    const onScroll = () => setScrolled(window.scrollY > 40)
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  const loadPosters = useCallback((ids: number[]) => {
    if (!meta?.posters_enabled) return
    const todo = [...new Set(ids)].filter((id) => !(id in posters))
    if (!todo.length) return
    api.posters(todo).then((r) => setPosters((p) => ({ ...p, ...Object.fromEntries(Object.entries(r).map(([k, v]) => [Number(k), v])) }))).catch(() => {})
  }, [meta, posters])

  useEffect(() => { loadPosters(picked.map((m) => m.id)) }, [picked, loadPosters])

  const scrollTo = (id: string) => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })

  const pick = (m: Movie) => setPicked((p) => (p.length >= MAX_SEATS || p.some((x) => x.id === m.id) ? p : [...p, m]))
  const persona = (p: Persona) => { setPicked(p.movies.slice(0, MAX_SEATS)); setResult(null); setCompare(null) }

  const run = async () => {
    if (!picked.length) return
    setRunning(true); setRunError(null); setCompare(null)
    try {
      const r = await api.recommend({ picked: picked.map((m) => m.id), model, mmr_lambda: model === 'als' ? lambda : null, filters })
      setResult(r)
      loadPosters(r.items.map((i) => i.id))
      requestAnimationFrame(() => screenRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
    } catch {
      setRunError('Не вдалося отримати рекомендації: сервер не відповідає. Перевірте, що його запущено.')
    } finally {
      setRunning(false)
    }
  }

  const runCompare = async () => {
    try {
      const c = await api.compare({ picked: picked.map((m) => m.id), mmr_lambda: lambda, filters })
      setCompare(c)
      loadPosters([...c.als.items, ...c.genres.items, ...c.popular.items].map((i) => i.id))
      requestAnimationFrame(() => compareRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
    } catch {
      setRunError('Не вдалося порівняти моделі.')
    }
  }

  const pickedTitles = Object.fromEntries(picked.map((m) => [m.id, m.title]))

  return (
    <>
      <motion.div className="progress" style={{ scaleX: progress }} aria-hidden />
      <nav className={`nav ${scrolled ? 'is-scrolled' : ''}`}>
        <button className="nav-logo" onClick={() => scrollTo('top')} aria-label="На початок">
          <span className="nav-bulb" /> CineMatch
        </button>
        <div className="nav-links">
          <button onClick={() => scrollTo('kasa')}>Улюблені фільми</button>
          <button onClick={() => scrollTo('seans')}>Рекомендації</button>
          <button onClick={() => scrollTo('backstage')}>Як це працює</button>
        </div>
        <span className="nav-seats" aria-label={`Обрано ${picked.length} з ${MAX_SEATS}`}>
          {Array.from({ length: MAX_SEATS }, (_, i) => <i key={i} className={i < picked.length ? 'on' : ''} />)}
        </span>
      </nav>

      <Hero counts={meta?.counts ?? null} onStart={() => scrollTo('kasa')} />
      <HowItWorks />

      {bootError && (
        <p className="notice notice-error boot-error">
          Не вдається зв’язатися з API. Запустіть бекенд: <code>.venv/bin/uvicorn app.server:app --port 8000</code>
        </p>
      )}

      {meta && (
        <main>
          <Act id="kasa" no="Крок 1" title="Що ви любите дивитися?" sub="Знайдіть 3–5 фільмів, які вам сподобались. За ними CineMatch зрозуміє ваш смак.">
            <div className="kasa-grid">
              <BoxOffice picked={picked} maxSeats={MAX_SEATS} personas={meta.personas} onPick={pick} onPersona={persona} />
              <div className="kasa-side">
                <Favourites picked={picked} maxSeats={MAX_SEATS} posters={posters}
                  onRemove={(id) => setPicked((p) => p.filter((m) => m.id !== id))}
                  onClear={() => { setPicked([]); setResult(null); setCompare(null) }} />
              </div>
            </div>
          </Act>

          <Act id="seans" no="Крок 2" title="Як підбирати?" sub="Три різні алгоритми. Оберіть один — або порівняйте всі три й подивіться, який радить краще.">
            <Projector meta={meta} model={model} setModel={setModel} lambda={lambda} setLambda={setLambda}
              filters={filters} setFilters={setFilters} canRun={picked.length > 0} running={running} onRun={run} />
            {runError && <p className="notice notice-error">{runError}</p>}
            <div ref={screenRef} className="screen-anchor">
              <AnimatePresence mode="wait">
                {result && (
                  <motion.div key={JSON.stringify([result.model, result.items.map((i) => i.id)])} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                    <Screen meta={meta} result={result} posters={posters} pickedTitles={pickedTitles}
                      onOpen={(item) => setOpen({ item, model: result.model })} onCompare={runCompare} />
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
            <div ref={compareRef} className="screen-anchor">
              {compare && (
                <>
                  <header className="sub-head">
                    <span className="act-no">Порівняння</span>
                    <h3>Що порадив би кожен алгоритм</h3>
                  </header>
                  <Compare meta={meta} data={compare} metrics={metrics?.models ?? []} posters={posters} onOpen={(item, m) => setOpen({ item, model: m })} />
                </>
              )}
            </div>
          </Act>

          <Act id="backstage" no="Про проєкт" title="Як це працює" sub="Як 32 мільйони оцінок перетворюються на ваші рекомендації — і наскільки точно це працює.">
            <Backstage metrics={metrics} />
          </Act>
        </main>
      )}

      <footer className="credits">
        <span className="kicker">Команда проєкту</span>
        <dl>
          <div><dt>Data Engineering</dt><dd>Данило Куриляк</dd></div>
          <div><dt>Data Analytics</dt><dd>Аліна Боднар</dd></div>
          <div><dt>Recommendation Engine</dt><dd>Софія Вітчинкіна</dd></div>
          <div><dt>Data Product</dt><dd>Захар Вереснюк</dd></div>
        </dl>
        <p className="credits-small">
          Команда «Вишня» · Big Data, 2026 · Дані: <a href="https://grouplens.org/datasets/movielens/32m/" target="_blank" rel="noreferrer">MovieLens 32M, GroupLens Research</a>
          {' '}(Harper &amp; Konstan, 2015). Використано лише в навчальних цілях. Постери, якщо ввімкнені, — TMDB; цей продукт не схвалений і не сертифікований TMDB.
        </p>
      </footer>

      <AnimatePresence>
        {open && (
          <TicketModal
            item={open.item}
            model={open.model}
            poster={posters[open.item.id]}
            canAdd={picked.length < MAX_SEATS}
            isPicked={picked.some((m) => m.id === open.item.id)}
            onAdd={() => { pick(open.item); setOpen(null) }}
            onClose={() => setOpen(null)}
          />
        )}
      </AnimatePresence>
    </>
  )
}
