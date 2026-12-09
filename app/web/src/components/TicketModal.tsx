import { motion } from 'motion/react'
import { useEffect } from 'react'
import { fmt, genreUk, type RecItem } from '../api'
import Poster from './Poster'
import { reasonFor } from './Screen'

interface Props {
  item: RecItem
  model: string
  poster: string | null | undefined
  canAdd: boolean
  isPicked: boolean
  onAdd: () => void
  onClose: () => void
}

export default function TicketModal({ item, model, poster, canAdd, isPicked, onAdd, onClose }: Props) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => { window.removeEventListener('keydown', onKey); document.body.style.overflow = '' }
  }, [onClose])
  const why = reasonFor(item, model)
  return (
    <motion.div className="modal-backdrop" onClick={onClose} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      <motion.div
        className="big-ticket"
        role="dialog"
        aria-modal="true"
        aria-label={item.title}
        onClick={(e) => e.stopPropagation()}
        initial={{ y: 80, rotate: -3, opacity: 0 }}
        animate={{ y: 0, rotate: 0, opacity: 1 }}
        exit={{ y: 60, opacity: 0 }}
        transition={{ type: 'spring', stiffness: 200, damping: 22 }}
      >
        <div className="big-ticket-poster"><Poster movie={item} url={poster} size="lg" /></div>
        <div className="big-ticket-body">
          <button className="modal-close" onClick={onClose} aria-label="Закрити">×</button>
          <span className="kicker">Рекомендація № {item.rank} · {item.year ?? 'рік невідомий'}</span>
          <h3 className="big-ticket-title">{item.title}</h3>
          {item.original_title && <p className="big-ticket-original">{item.original_title}</p>}
          <div className="chips">
            {item.genres.map((g) => <span key={g} className="chip is-static">{genreUk(g)}</span>)}
            {item.is_long_tail && <span className="chip is-gem">Прихована перлина</span>}
          </div>
          <div className="why-box">
            <span className="why-title">Чому саме цей?</span>
            <p><b>{why.lead}.</b> {why.text.charAt(0).toUpperCase() + why.text.slice(1)}.</p>
            <small>Пояснення описує логіку алгоритму, а не точну причину ваших уподобань.</small>
          </div>
          <dl className="ticket-facts">
            <div><dt>Оцінок глядачів</dt><dd>{fmt(item.popularity)}</dd></div>
            {model !== 'popular' && <div><dt>Оцінка моделі</dt><dd>{item.score.toFixed(3)}</dd></div>}
            <div><dt>Місце у списку</dt><dd>{item.rank}</dd></div>
          </dl>
          <div className="ticket-actions">
            {item.imdb_id && <a className="ghost-btn" href={`https://www.imdb.com/title/tt${item.imdb_id}/`} target="_blank" rel="noreferrer">IMDb ↗</a>}
            {item.tmdb_id && <a className="ghost-btn" href={`https://www.themoviedb.org/movie/${item.tmdb_id}`} target="_blank" rel="noreferrer">TMDB ↗</a>}
            <button className="solid-btn" disabled={!canAdd || isPicked} onClick={onAdd}>
              {isPicked ? 'Уже в улюблених' : canAdd ? 'Додати до улюблених' : 'Уже 5 улюблених'}
            </button>
          </div>
        </div>
      </motion.div>
    </motion.div>
  )
}
