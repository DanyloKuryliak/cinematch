import { animate, motion, useMotionValue, useReducedMotion, useTransform } from 'motion/react'
import { useEffect } from 'react'
import { fmt } from '../api'

function Bulbs({ count, side }: { count: number; side: 'top' | 'bottom' | 'left' | 'right' }) {
  return (
    <div className={`bulbs bulbs-${side}`} aria-hidden>
      {Array.from({ length: count }, (_, i) => (
        <span key={i} className="bulb" style={{ animationDelay: `${(i % 3) * 0.33}s` }} />
      ))}
    </div>
  )
}

function Counter({ to, delay }: { to: number; delay: number }) {
  const value = useMotionValue(0)
  const text = useTransform(value, (v) => fmt(Math.round(v)))
  useEffect(() => {
    const controls = animate(value, to, { duration: 2.2, delay, ease: [0.16, 1, 0.3, 1] })
    return () => controls.stop()
  }, [to, delay, value])
  return <motion.span>{text}</motion.span>
}

export function Curtain({ side, open }: { side: 'left' | 'right'; open: boolean }) {
  const reduce = useReducedMotion()
  return (
    <motion.div
      className={`curtain curtain-${side}`}
      initial={{ x: 0 }}
      animate={{ x: open ? (side === 'left' ? '-86%' : '86%') : 0 }}
      transition={reduce ? { duration: 0 } : { duration: 2.1, ease: [0.65, 0, 0.35, 1], delay: 0.35 }}
      aria-hidden
    >
      <div className="curtain-sheen" />
      <div className="curtain-tie" />
    </motion.div>
  )
}

interface Props {
  counts: { ratings: number; users: number; movies: number } | null
  onStart: () => void
}

export default function Hero({ counts, onStart }: Props) {
  return (
    <section className="hero" id="top">
      <div className="spot spot-a" aria-hidden />
      <div className="spot spot-b" aria-hidden />
      <div className="hero-stage">
        <motion.div
          className="marquee"
          initial={{ opacity: 0, scale: 0.92, y: 20 }}
          animate={{ opacity: 1, scale: 1, y: 0 }}
          transition={{ duration: 1.2, delay: 1.3, ease: [0.16, 1, 0.3, 1] }}
        >
          <Bulbs count={16} side="top" />
          <Bulbs count={16} side="bottom" />
          <Bulbs count={5} side="left" />
          <Bulbs count={5} side="right" />
          <div className="marquee-inner">
            <span className="marquee-kicker">Рекомендації фільмів · MovieLens 32M</span>
            <h1 className="marquee-title">CineMatch</h1>
            <span className="marquee-sub">підбирає фільми під ваш смак</span>
          </div>
        </motion.div>

        <motion.p
          className="hero-question"
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.9, delay: 2.0 }}
        >
          Назвіть кілька фільмів, які вам подобаються, — і отримайте <em>10 нових порад</em> з поясненням,
          чому саме вони. Поради ґрунтуються на <em>32 мільйонах оцінок</em> реальних глядачів.
        </motion.p>

        <motion.button
          className="ticket-btn"
          onClick={onStart}
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.9, delay: 2.3 }}
          whileHover={{ rotate: -2, scale: 1.04 }}
          whileTap={{ scale: 0.97 }}
        >
          <span className="ticket-btn-main">Підібрати фільми</span>
          <span className="ticket-btn-arrow" aria-hidden>↓</span>
        </motion.button>

        {counts && (
          <motion.dl
            className="hero-stats"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 1, delay: 2.5 }}
          >
            <div><dt>оцінок</dt><dd><Counter to={counts.ratings} delay={2.5} /></dd></div>
            <div><dt>глядачів</dt><dd><Counter to={counts.users} delay={2.6} /></dd></div>
            <div><dt>фільмів</dt><dd><Counter to={counts.movies} delay={2.7} /></dd></div>
          </motion.dl>
        )}
      </div>
      <div className="valance" aria-hidden />
      <Curtain side="left" open />
      <Curtain side="right" open />
      <div className="hero-floor" aria-hidden />
    </section>
  )
}
