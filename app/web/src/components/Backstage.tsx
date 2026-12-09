import { motion } from 'motion/react'
import type { Metrics } from '../api'

const PIPELINE = [
  { t: 'MovieLens 32M', d: '4 CSV від GroupLens, перевірені MD5' },
  { t: 'Bronze', d: 'сирі Delta-таблиці як є' },
  { t: 'Silver', d: 'очищені, UTC-час, цілісність ключів' },
  { t: 'Gold', d: 'жанри, статистика, взаємодії' },
  { t: 'EDA', d: '8 графіків про оцінки й глядачів' },
  { t: 'ALS + MMR', d: 'Spark MLlib, rank 64, λ 0.5' },
  { t: 'CineMatch', d: 'fold-in нового глядача за мілісекунди' },
]

const FACTS = [
  { n: '49.8%', t: 'оцінок — 4 зірки або вище. Високий бал сам по собі мало що каже.' },
  { n: '62.1%', t: 'оцінених фільмів мають менше 10 оцінок: середні в них нестабільні.' },
  { n: '102 929', t: 'оцінок у «Втечі з Шоушенка» — найбільше в датасеті, середня 4.40.' },
  { n: '72', t: 'оцінки — медіана на одного глядача. Дуже різна кількість інформації.' },
  { n: '3.26', t: 'середня в глядачів з 1000+ оцінок проти 3.78 у тих, хто має 25–49.' },
  { n: '6 081', t: 'фільм поєднує комедію й драму — найчастіша пара жанрів.' },
]

const LIMITS = [
  'Оцінка ≠ перегляд: ми бачимо лише фільми, які люди вирішили оцінити.',
  'Модель знає тільки фільми, оцінені до 05.11.2020, і рекомендує ті, що мають ≥ 20 оцінок у train.',
  'Демо з 5 обраних фільмів — оптимістичне: у симуляції вибір брали з історії самих користувачів.',
  'Пояснення «бо вам сподобався X» — найближчий обраний фільм у просторі ALS, тому інколи виглядає дивно.',
  'Параметри ALS не тюнились: rank 64, regParam 0.05, alpha 10, 10 ітерацій.',
]

function Bars({ metrics, field, title }: { metrics: Metrics; field: 'recall_at_10' | 'ndcg_at_10'; title: string }) {
  const max = Math.max(...metrics.models.map((m) => m[field]))
  return (
    <div className="bars">
      <span className="bars-title">{title}</span>
      {metrics.models.map((m, i) => (
        <div key={m.id} className={`bar-row ${m.id.startsWith('als') && m.id !== 'als_explicit' ? 'is-best' : ''}`}>
          <span className="bar-label">{m.label}</span>
          <span className="bar-track">
            <motion.span
              className="bar-fill"
              initial={{ width: 0 }}
              whileInView={{ width: `${(m[field] / max) * 100}%` }}
              viewport={{ once: true }}
              transition={{ duration: 1, delay: i * 0.08, ease: [0.16, 1, 0.3, 1] }}
            />
          </span>
          <span className="bar-value">{m[field].toFixed(3)}</span>
        </div>
      ))}
    </div>
  )
}

function MmrChart({ metrics }: { metrics: Metrics }) {
  const pts = metrics.mmr_curve
  if (pts.length < 2) return null
  const W = 420, H = 230, P = 40
  const xs = pts.map((p) => p.ild), ys = pts.map((p) => p.ndcg_at_10)
  const x0 = Math.min(...xs) - 0.01, x1 = Math.max(...xs) + 0.01
  const y0 = Math.min(...ys) - 0.002, y1 = Math.max(...ys) + 0.002
  const sx = (v: number) => P + ((v - x0) / (x1 - x0)) * (W - P * 1.6)
  const sy = (v: number) => H - P - ((v - y0) / (y1 - y0)) * (H - P * 1.8)
  const path = pts.map((p, i) => `${i ? 'L' : 'M'}${sx(p.ild)},${sy(p.ndcg_at_10)}`).join(' ')
  return (
    <figure className="mmr-chart">
      <figcaption>Точність проти різноманіття: кожна точка — λ у MMR</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Графік NDCG@10 проти ILD для різних λ">
        <line x1={P} y1={H - P} x2={W - P * 0.6} y2={H - P} className="axis" />
        <line x1={P} y1={P * 0.8} x2={P} y2={H - P} className="axis" />
        <text x={W - P * 0.6} y={H - P + 26} textAnchor="end" className="axis-label">різноманіття жанрів (ILD) →</text>
        <text x={P - 8} y={P * 0.6} className="axis-label">↑ NDCG@10</text>
        <motion.path d={path} className="curve" initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true }} transition={{ duration: 1.4 }} />
        {pts.map((p) => (
          <g key={p.lambda} className={p.lambda === 0.5 ? 'pt is-chosen' : 'pt'}>
            <circle cx={sx(p.ild)} cy={sy(p.ndcg_at_10)} r={p.lambda === 0.5 ? 7 : 4.5} />
            <text x={sx(p.ild)} y={sy(p.ndcg_at_10) - 12} textAnchor="middle">λ {p.lambda}</text>
          </g>
        ))}
      </svg>
    </figure>
  )
}

export default function Backstage({ metrics }: { metrics: Metrics | null }) {
  const pop = metrics?.models.find((m) => m.id === 'popularity')
  const als = metrics?.models.find((m) => m.id === 'als')
  const gainR = pop && als ? Math.round((als.recall_at_10 / pop.recall_at_10 - 1) * 100) : null
  const gainN = pop && als ? Math.round((als.ndcg_at_10 / pop.ndcg_at_10 - 1) * 100) : null
  return (
    <div className="backstage">
      <div className="filmstrip" role="list" aria-label="Пайплайн даних">
        {PIPELINE.map((s, i) => (
          <motion.div key={s.t} role="listitem" className="frame" initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.08 }}>
            <span className="frame-no">{String(i + 1).padStart(2, '0')}</span>
            <span className="frame-title">{s.t}</span>
            <span className="frame-desc">{s.d}</span>
          </motion.div>
        ))}
      </div>

      {metrics && metrics.models.length > 0 && (
        <div className="verdict">
          <div className="verdict-text">
            <span className="kicker">Результат перевірки</span>
            <h3>Персональні поради точніші за популярне.</h3>
            <p>
              Implicit ALS обходить список популярних на <b>{gainR}%</b> за Recall@10 і на <b>{gainN}%</b> за NDCG@10.
              Жанрова модель самостійно програє: жанри надто грубі, щоб вгадати смак.
              Explicit ALS добре передбачає зірки, але 96% його порад — маловідомі фільми, тож і він програє.
            </p>
            <p className="small">Релевантний фільм — той, що отримав 4+ зірки в test-періоді. Оцінено на {metrics.models[0].n_users.toLocaleString('uk-UA')} користувачах.</p>
          </div>
          <div className="verdict-charts">
            <Bars metrics={metrics} field="ndcg_at_10" title="NDCG@10 — чи високо в списку стоїть влучання" />
            <Bars metrics={metrics} field="recall_at_10" title="Recall@10 — яку частку улюблених знайдено" />
          </div>
        </div>
      )}

      {metrics && <MmrChart metrics={metrics} />}

      <div className="facts">
        <span className="kicker">З аналітики даних</span>
        <div className="facts-grid">
          {FACTS.map((f, i) => (
            <motion.div key={f.n} className="fact" initial={{ opacity: 0, scale: 0.95 }} whileInView={{ opacity: 1, scale: 1 }} viewport={{ once: true }} transition={{ delay: i * 0.06 }}>
              <span className="fact-n">{f.n}</span>
              <span className="fact-t">{f.t}</span>
            </motion.div>
          ))}
        </div>
      </div>

      <div className="limits">
        <span className="kicker">Чесно про обмеження</span>
        <ul>{LIMITS.map((l) => <li key={l}>{l}</li>)}</ul>
      </div>
    </div>
  )
}
