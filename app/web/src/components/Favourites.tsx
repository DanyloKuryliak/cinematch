import { AnimatePresence, motion } from 'motion/react'
import type { Movie } from '../api'
import Poster from './Poster'

interface Props {
  picked: Movie[]
  maxSeats: number
  posters: Record<number, string | null>
  onRemove: (id: number) => void
  onClear: () => void
}

/** "Your favourite films": up to five poster slots that fill as the user adds films. */
export default function Favourites({ picked, maxSeats, posters, onRemove, onClear }: Props) {
  const left = Math.max(0, 3 - picked.length)
  return (
    <div className="row">
      <div className="row-head">
        <span className="row-label">Ваші улюблені фільми</span>
        <span className="row-count">
          {picked.length} з {maxSeats}
          {picked.length > 0 && <button className="link-btn" onClick={onClear}>очистити</button>}
        </span>
      </div>
      <div className="shelf">
        {Array.from({ length: maxSeats }, (_, i) => {
          const m = picked[i]
          return (
            <div key={i} className={`slot ${m ? 'is-taken' : ''}`}>
              <AnimatePresence mode="popLayout">
                {m ? (
                  <motion.div
                    key={m.id}
                    className="slot-film"
                    initial={{ y: -30, opacity: 0, scale: 0.9 }}
                    animate={{ y: 0, opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.8 }}
                    transition={{ type: 'spring', stiffness: 260, damping: 22 }}
                  >
                    <Poster movie={m} url={posters[m.id]} size="xs" showText={false} />
                    <button className="slot-remove" onClick={() => onRemove(m.id)} aria-label={`Прибрати ${m.title}`}>×</button>
                  </motion.div>
                ) : (
                  <motion.span key="empty" className="slot-empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
                    <b>+</b>
                    <small>фільм {i + 1}</small>
                  </motion.span>
                )}
              </AnimatePresence>
              <span className="slot-caption">{m ? m.title : ' '}</span>
            </div>
          )
        })}
      </div>
      <p className="row-hint">
        {picked.length === 0 && 'Знайдіть фільм ліворуч і натисніть «+». Найкраще працює з 3–5 фільмами.'}
        {picked.length > 0 && left > 0 && `Додайте ще ${left} — і рекомендації стануть помітно точнішими.`}
        {picked.length >= 3 && 'Достатньо, щоб зрозуміти ваш смак. Переходьте до кроку 2.'}
      </p>
    </div>
  )
}
