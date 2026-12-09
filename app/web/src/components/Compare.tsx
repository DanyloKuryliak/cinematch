import { motion } from 'motion/react'
import { useState } from 'react'
import type { CompareResult, Meta, MetricRow, ModelId, RecItem } from '../api'
import Poster from './Poster'

interface Props {
  meta: Meta
  data: CompareResult
  metrics: MetricRow[]
  posters: Record<number, string | null>
  onOpen: (item: RecItem, model: ModelId) => void
}

const ORDER: ModelId[] = ['popular', 'genres', 'als']

export default function Compare({ meta, data, metrics, posters, onOpen }: Props) {
  const [hover, setHover] = useState<number | null>(null)
  const seen = new Map<number, number>()
  ORDER.forEach((m) => data[m].items.forEach((i) => seen.set(i.id, (seen.get(i.id) ?? 0) + 1)))
  return (
    <div className="compare">
      <div className="compare-cols">
        {ORDER.map((m, col) => {
          const info = meta.models.find((x) => x.id === m)!
          const row = metrics.find((r) => r.id === info.metric_key)
          return (
            <motion.div key={m} className={`compare-col compare-${m}`} initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: col * 0.12 }}>
              <div className="compare-head">
                <span className="compare-name">{info.label}</span>
                {row && (
                  <span className="compare-metrics">
                    Recall@10 <b>{row.recall_at_10.toFixed(3)}</b> · NDCG@10 <b>{row.ndcg_at_10.toFixed(3)}</b>
                  </span>
                )}
              </div>
              <ol>
                {data[m].items.map((item) => {
                  const shared = (seen.get(item.id) ?? 0) > 1
                  return (
                    <li key={item.id}>
                      <button
                        className={`compare-item ${shared ? 'is-shared' : ''} ${hover === item.id ? 'is-hover' : ''}`}
                        onMouseEnter={() => setHover(item.id)}
                        onMouseLeave={() => setHover(null)}
                        onFocus={() => setHover(item.id)}
                        onBlur={() => setHover(null)}
                        onClick={() => onOpen(item, m)}
                      >
                        <span className="compare-rank">{item.rank}</span>
                        <Poster movie={item} url={posters[item.id]} size="xs" showText={false} />
                        <span className="compare-title">{item.title}<small>{item.year ?? ''}</small></span>
                        {item.is_long_tail && <span className="dot-gem" title="Прихована перлина" />}
                      </button>
                    </li>
                  )
                })}
              </ol>
            </motion.div>
          )
        })}
      </div>
      <p className="compare-note">
        Спільних фільмів: «схожі глядачі» і «схожі жанри» — <b>{data.overlap.als_genres}</b>, «схожі глядачі» і популярне — <b>{data.overlap.als_popular}</b>, «схожі жанри» і популярне — <b>{data.overlap.genres_popular}</b>.
        Фільми, що є в кількох списках, підсвічені. Метрики пораховано командою на 7 660 користувачах (train до 05.11.2020, test після).
      </p>
    </div>
  )
}
