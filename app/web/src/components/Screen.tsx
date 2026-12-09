import { motion } from 'motion/react'
import { fmt, genreUk, plural, type Meta, type RecItem, type RecResult } from '../api'
import Poster from './Poster'

export function reasonFor(item: RecItem, model: string) {
  if (model === 'popular' || !item.because) {
    return { lead: 'Один з найпопулярніших', text: `${fmt(item.popularity)} ${plural(item.popularity, 'оцінка', 'оцінки', 'оцінок')} до листопада 2020` }
  }
  const shared = item.shared_genres.map(genreUk).join(', ')
  if (model === 'genres') {
    return { lead: `Жанри як у «${item.because.title}»`, text: shared || 'схожий набір жанрів' }
  }
  return {
    lead: `Бо вам сподобався «${item.because.title}»`,
    text: shared ? `глядачі зі схожим смаком любили обидва · спільне: ${shared}` : 'глядачі зі схожим смаком любили обидва',
  }
}

interface Props {
  meta: Meta
  result: RecResult
  posters: Record<number, string | null>
  pickedTitles: Record<number, string>
  onOpen: (item: RecItem) => void
  onCompare: () => void
}

export default function Screen({ meta, result, posters, pickedTitles, onOpen, onCompare }: Props) {
  const modelLabel = meta.models.find((m) => m.id === result.model)?.label
  const outside = result.picked_without_model.map((id) => pickedTitles[id]).filter(Boolean)
  return (
    <div className="screen-wrap">
      <div className="beam" aria-hidden />
      <motion.div className="screen" initial={{ opacity: 0, scaleY: 0.96 }} animate={{ opacity: 1, scaleY: 1 }} transition={{ duration: 0.7 }}>
        <div className="screen-head">
          <div>
            <span className="kicker">Ваші рекомендації · {modelLabel}</span>
            <h3 className="screen-title">{result.items.length} фільмів для вас</h3>
          </div>
          <button className="ghost-btn" onClick={onCompare}>Порівняти три алгоритми →</button>
        </div>

        {result.fallback_to_popular && (
          <p className="notice notice-warn">
            Алгоритм не знає жодного з ваших фільмів: він навчений на оцінках до листопада 2020. Тому показуємо популярне. Додайте кілька фільмів, що вийшли раніше.
          </p>
        )}
        {!result.fallback_to_popular && outside.length > 0 && result.model === 'als' && (
          <p className="notice">
            {outside.map((t) => `«${t}»`).join(', ')} алгоритм поки не знає: фільм вийшов після листопада 2020. Тому ваш смак визначено за іншими улюбленими фільмами.
          </p>
        )}
        {result.items.length === 0 && (
          <p className="notice">З такими фільтрами не лишилось жодного фільму. Послабте фільтри.</p>
        )}

        <ol className="billboard">
          {result.items.map((item, i) => {
            const why = reasonFor(item, result.model)
            return (
              <motion.li
                key={`${result.model}-${item.id}`}
                initial={{ opacity: 0, y: 60, rotate: i % 2 ? 4 : -4 }}
                animate={{ opacity: 1, y: 0, rotate: 0 }}
                transition={{ delay: 0.25 + i * 0.07, type: 'spring', stiffness: 140, damping: 18 }}
              >
                <button className="film-card" onClick={() => onOpen(item)}>
                  <span className="film-rank">{item.rank}</span>
                  {item.is_long_tail && <span className="gem">Прихована перлина</span>}
                  <Poster movie={item} url={posters[item.id]} size="md" />
                  <span className="film-info">
                    <span className="film-title">{item.title}</span>
                    <span className="film-meta">{item.year ?? '—'} · {item.genres.slice(0, 3).map(genreUk).join(' · ')}</span>
                    <span className="film-why"><b>{why.lead}</b>{why.text}</span>
                    {result.model !== 'popular' && (
                      <span className="match" title={`Оцінка моделі: ${item.score.toFixed(3)} (не зірки)`}>
                        <span className="match-bar"><motion.span initial={{ width: 0 }} animate={{ width: `${Math.max(6, item.relative_score * 100)}%` }} transition={{ delay: 0.6 + i * 0.07, duration: 0.8 }} /></span>
                        <span className="match-label">збіг</span>
                      </span>
                    )}
                  </span>
                </button>
              </motion.li>
            )
          })}
        </ol>
      </motion.div>
    </div>
  )
}
