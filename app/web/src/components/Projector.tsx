import { AnimatePresence, motion } from 'motion/react'
import { useState } from 'react'
import type { Filters, Meta, ModelId } from '../api'

const REEL_ICONS: Record<ModelId, React.ReactNode> = {
  popular: (
    <svg viewBox="0 0 48 48" aria-hidden>
      <path d="M12 18h24l-3 24H15z" fill="currentColor" opacity=".25" />
      <path d="M12 18h24l-3 24H15z M18 18l1.5 24 M24 18v24 M30 18l-1.5 24" fill="none" stroke="currentColor" strokeWidth="2" />
      <circle cx="16" cy="13" r="4" fill="currentColor" /><circle cx="24" cy="10" r="5" fill="currentColor" /><circle cx="32" cy="13" r="4" fill="currentColor" />
    </svg>
  ),
  genres: (
    <svg viewBox="0 0 48 48" aria-hidden>
      <path d="M6 10h18v14c0 6-4 10-9 10s-9-4-9-10z" fill="currentColor" opacity=".9" />
      <path d="M24 16h18v14c0 6-4 10-9 10s-9-4-9-10z" fill="none" stroke="currentColor" strokeWidth="2" />
      <circle cx="11" cy="18" r="1.8" fill="#0c0809" /><circle cx="19" cy="18" r="1.8" fill="#0c0809" />
      <path d="M10 26q5 4 10 0" stroke="#0c0809" strokeWidth="2" fill="none" />
      <circle cx="29" cy="24" r="1.8" fill="currentColor" /><circle cx="37" cy="24" r="1.8" fill="currentColor" />
      <path d="M28 34q5-4 10 0" stroke="currentColor" strokeWidth="2" fill="none" />
    </svg>
  ),
  als: (
    <svg viewBox="0 0 48 48" aria-hidden>
      <circle cx="24" cy="24" r="19" fill="none" stroke="currentColor" strokeWidth="2.5" />
      <circle cx="24" cy="24" r="4" fill="currentColor" />
      {[0, 60, 120, 180, 240, 300].map((a) => (
        <circle key={a} cx={24 + 11 * Math.cos((a * Math.PI) / 180)} cy={24 + 11 * Math.sin((a * Math.PI) / 180)} r="4.5" fill="currentColor" opacity=".85" />
      ))}
    </svg>
  ),
}

interface Props {
  meta: Meta
  model: ModelId
  setModel: (m: ModelId) => void
  lambda: number
  setLambda: (v: number) => void
  filters: Filters
  setFilters: (f: Filters) => void
  canRun: boolean
  running: boolean
  onRun: () => void
}

export default function Projector({ meta, model, setModel, lambda, setLambda, filters, setFilters, canRun, running, onRun }: Props) {
  const [open, setOpen] = useState(false)
  const activeFilters = filters.genres.length + (filters.year_from ? 1 : 0) + (filters.year_to ? 1 : 0) + (filters.hidden_gems ? 1 : 0)
  const toggleGenre = (g: string) =>
    setFilters({ ...filters, genres: filters.genres.includes(g) ? filters.genres.filter((x) => x !== g) : [...filters.genres, g] })

  return (
    <div className="projector">
      <div className="reels" role="radiogroup" aria-label="Модель рекомендацій">
        {meta.models.map((m) => (
          <button
            key={m.id}
            role="radio"
            aria-checked={model === m.id}
            className={`reel ${model === m.id ? 'is-active' : ''}`}
            onClick={() => setModel(m.id)}
          >
            <span className="reel-icon">{REEL_ICONS[m.id]}</span>
            <span className="reel-label">{m.label}</span>
            <span className="reel-about">{m.about}</span>
            {m.id === 'als' && <span className="reel-badge">найточніший</span>}
          </button>
        ))}
      </div>

      <AnimatePresence initial={false}>
        {model === 'als' && (
          <motion.div className="dial" initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}>
            <div className="dial-inner">
              <div className="dial-labels">
                <span>Точніше</span>
                <span className="dial-value" title="Параметр MMR λ">λ {lambda.toFixed(1)}</span>
                <span>Різноманітніше</span>
              </div>
              <input
                type="range" min={0} max={1} step={0.1}
                value={1 - lambda}
                onChange={(e) => setLambda(Math.round((1 - Number(e.target.value)) * 10) / 10)}
                aria-label="Баланс точності та різноманіття (MMR λ)"
                style={{ ['--fill' as string]: `${(1 - lambda) * 100}%` }}
              />
              <p className="dial-hint">
                {lambda >= 1 ? 'Максимально точно, але в списку можуть повторюватися ті самі жанри.'
                  : lambda === meta.mmr_lambda ? 'Рекомендовано: майже так само точно, але жанри в списку різноманітніші.'
                  : lambda < 0.5 ? 'Дуже різні жанри, але поради стають менш точними.'
                  : 'Трохи більше різних жанрів, точність майже не змінюється.'}
              </p>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="filters">
        <button className="filters-toggle" onClick={() => setOpen(!open)} aria-expanded={open}>
          Фільтри рекомендацій {activeFilters > 0 && <span className="filters-count">{activeFilters}</span>}
          <span className={`chev ${open ? 'is-open' : ''}`} aria-hidden>⌄</span>
        </button>
        <AnimatePresence initial={false}>
          {open && (
            <motion.div className="filters-body" initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}>
              <div className="filters-inner">
                <div className="filter-group">
                  <span className="filter-label">Жанри (будь-який з обраних)</span>
                  <div className="chips">
                    {meta.genres.filter((g) => g.id !== 'IMAX').map((g) => (
                      <button key={g.id} className={`chip ${filters.genres.includes(g.id) ? 'is-on' : ''}`} onClick={() => toggleGenre(g.id)} aria-pressed={filters.genres.includes(g.id)}>
                        {g.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="filter-row">
                  <div className="filter-group">
                    <span className="filter-label">Роки випуску</span>
                    <div className="years">
                      <input type="number" placeholder={String(meta.year_min)} min={meta.year_min} max={meta.year_max}
                        value={filters.year_from ?? ''} aria-label="Рік від"
                        onChange={(e) => setFilters({ ...filters, year_from: e.target.value ? Number(e.target.value) : null })} />
                      <span>—</span>
                      <input type="number" placeholder={String(meta.year_max)} min={meta.year_min} max={meta.year_max}
                        value={filters.year_to ?? ''} aria-label="Рік до"
                        onChange={(e) => setFilters({ ...filters, year_to: e.target.value ? Number(e.target.value) : null })} />
                    </div>
                  </div>
                  <label className="switch">
                    <input type="checkbox" checked={filters.hidden_gems} onChange={(e) => setFilters({ ...filters, hidden_gems: e.target.checked })} />
                    <span className="switch-track"><span className="switch-thumb" /></span>
                    <span>
                      <b>Тільки приховані перлини</b>
                      <small>фільми поза «головою», яка збирає 80% усіх оцінок</small>
                    </span>
                  </label>
                </div>
                {activeFilters > 0 && (
                  <button className="link-btn" onClick={() => setFilters({ genres: [], year_from: null, year_to: null, hidden_gems: false })}>скинути фільтри</button>
                )}
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      <motion.button
        className={`run-btn ${running ? 'is-running' : ''}`}
        disabled={!canRun || running}
        onClick={onRun}
        whileHover={canRun ? { scale: 1.02 } : undefined}
        whileTap={canRun ? { scale: 0.98 } : undefined}
      >
        <span className="run-light" aria-hidden />
        {running ? 'Підбираємо…' : canRun ? 'Показати рекомендації' : 'Спершу додайте хоча б один фільм'}
        <span className="run-arrow" aria-hidden>▶</span>
      </motion.button>
    </div>
  )
}
