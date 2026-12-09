import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useRef, useState } from 'react'
import { api, fmt, genreUk, type Movie, type Persona } from '../api'
import Poster from './Poster'

interface Props {
  picked: Movie[]
  maxSeats: number
  personas: Persona[]
  onPick: (m: Movie) => void
  onPersona: (p: Persona) => void
}

export default function BoxOffice({ picked, maxSeats, personas, onPick, onPersona }: Props) {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<Movie[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    const ctrl = new AbortController()
    const t = setTimeout(() => {
      setLoading(true)
      api.search(query, ctrl.signal)
        .then((r) => { setResults(r); setError(null) })
        .catch((e) => { if (e.name !== 'AbortError') setError('Пошук недоступний: сервер не відповідає.') })
        .finally(() => setLoading(false))
    }, 160)
    return () => { clearTimeout(t); ctrl.abort() }
  }, [query])

  const pickedIds = new Set(picked.map((m) => m.id))
  const full = picked.length >= maxSeats

  return (
    <div className="boxoffice">
      <label className="booth" htmlFor="search">
        <span className="booth-sign">ПОШУК ФІЛЬМУ</span>
        <span className="booth-glass">
          <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden className="booth-icon">
            <circle cx="10.5" cy="10.5" r="6.5" fill="none" stroke="currentColor" strokeWidth="2.2" />
            <path d="M15.5 15.5 21 21" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
          </svg>
          <input
            id="search"
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Назва фільму англійською: matrix, amelie, totoro…"
            autoComplete="off"
            spellCheck={false}
          />
          {query && (
            <button className="booth-clear" onClick={() => { setQuery(''); inputRef.current?.focus() }} aria-label="Очистити пошук">×</button>
          )}
        </span>
      </label>

      <div className="programmes">
        <span className="programmes-label">Або спробуйте приклад смаку:</span>
        {personas.map((p) => (
          <button key={p.id} className="chip chip-programme" onClick={() => onPersona(p)} title={p.tagline}>
            {p.name}
          </button>
        ))}
      </div>

      <div className="results-head">
        <span>{query.trim() ? `Знайдено за «${query.trim()}»` : 'Популярні фільми'}</span>
        {loading && <span className="dots" aria-label="Шукаю"><i /><i /><i /></span>}
      </div>

      {error && <p className="notice notice-error">{error}</p>}
      {!error && !loading && results.length === 0 && (
        <p className="notice">Такого фільму в каталозі нема. Спробуйте англійську назву або оригінальну.</p>
      )}

      <ul className="tickets">
        <AnimatePresence initial={false} mode="popLayout">
          {results.map((m, i) => {
            const isPicked = pickedIds.has(m.id)
            return (
              <motion.li
                key={m.id}
                layout
                initial={{ opacity: 0, x: -24 }}
                animate={{ opacity: 1, x: 0, transition: { delay: i * 0.025 } }}
                exit={{ opacity: 0, x: 24 }}
              >
                <button
                  className={`ticket ${isPicked ? 'is-picked' : ''}`}
                  disabled={isPicked || full}
                  onClick={() => onPick(m)}
                  aria-label={`Додати ${m.title} до улюблених`}
                >
                  <span className="ticket-thumb"><Poster movie={m} size="xs" showText={false} /></span>
                  <span className="ticket-body">
                    <span className="ticket-title">{m.title} <small>{m.year ?? ''}</small></span>
                    {m.original_title && <span className="ticket-original">{m.original_title}</span>}
                    <span className="ticket-meta">
                      {m.genres.slice(0, 3).map(genreUk).join(' · ') || 'без жанру'}
                      <span className="ticket-pop">{fmt(m.popularity)} оцінок</span>
                    </span>
                  </span>
                  <span className="ticket-action" aria-hidden>{isPicked ? '✓' : '+'}</span>
                </button>
              </motion.li>
            )
          })}
        </AnimatePresence>
      </ul>
      {full && <p className="notice">Ви вже додали {maxSeats} фільмів. Приберіть один, щоб додати інший.</p>}
    </div>
  )
}
