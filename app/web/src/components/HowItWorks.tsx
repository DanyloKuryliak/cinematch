import { motion } from 'motion/react'

const STEPS = [
  { n: '1', t: 'Назвіть улюблені фільми', d: 'Знайдіть 3–5 фільмів, які вам подобаються. Це все, що потрібно, — без реєстрації.' },
  { n: '2', t: 'Оберіть спосіб підбору', d: 'Популярне, схожі жанри або схожі глядачі — алгоритм, навчений на 32 млн оцінок.' },
  { n: '3', t: 'Отримайте 10 порад', d: 'Кожна з поясненням: на який ваш фільм схожа і чим саме.' },
]

export default function HowItWorks() {
  return (
    <section id="how" className="how" aria-label="Як це працює">
      <span className="kicker">Як це працює</span>
      <ol className="how-steps">
        {STEPS.map((s, i) => (
          <motion.li key={s.n} initial={{ opacity: 0, y: 24 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.1 }}>
            <span className="how-n">{s.n}</span>
            <span className="how-t">{s.t}</span>
            <span className="how-d">{s.d}</span>
          </motion.li>
        ))}
      </ol>
    </section>
  )
}
