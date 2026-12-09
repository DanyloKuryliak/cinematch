import { useState } from 'react'
import type { Movie } from '../api'

type Palette = [bg: string, mid: string, accent: string, ink: string]

const PALETTES: Record<string, Palette> = {
  Horror: ['#120607', '#5c0a12', '#e0283f', '#f3e3d3'],
  'Sci-Fi': ['#070b24', '#1d2f8a', '#53e0ff', '#e8f1ff'],
  IMAX: ['#070b24', '#1d2f8a', '#53e0ff', '#e8f1ff'],
  Animation: ['#ffcb52', '#ff6f61', '#3a2bd1', '#1b0f10'],
  Comedy: ['#ffd23f', '#ff8c42', '#d7263d', '#1a0f0a'],
  Drama: ['#1d3b3a', '#3f7a6e', '#f2c57c', '#f6efe2'],
  Romance: ['#3b0b1e', '#c2185b', '#ffb3c7', '#fff0f4'],
  Crime: ['#0d0d0d', '#3a2a12', '#ffb100', '#f5e9d0'],
  Thriller: ['#0b0f14', '#243447', '#ff5a36', '#e9eef3'],
  Action: ['#1a0905', '#b3261e', '#ffb703', '#fff3e0'],
  Documentary: ['#e9e2d0', '#9c9282', '#262220', '#262220'],
  Western: ['#3d1f0c', '#b5651d', '#f4c27a', '#fff1dc'],
  War: ['#1f2416', '#56603a', '#d9c58b', '#f0ead2'],
  Fantasy: ['#170a2e', '#5b2a86', '#f7c948', '#f5eaff'],
  Musical: ['#2a0a3a', '#d6249f', '#ffd166', '#fff0fb'],
  Mystery: ['#0c0f2a', '#2e3a87', '#a3b8ff', '#eef1ff'],
  'Film-Noir': ['#0a0a0a', '#3c3c3c', '#f2f2f2', '#f2f2f2'],
  Children: ['#7ec8ff', '#ffe066', '#ff5d8f', '#14213d'],
  Adventure: ['#0f2a1d', '#2d6a4f', '#f4a259', '#f1faee'],
}
const DEFAULT: Palette = ['#1a1214', '#6d0716', '#ffcb52', '#f5ecdc']
const PRIORITY = ['Horror', 'Sci-Fi', 'Animation', 'Film-Noir', 'Western', 'War', 'Musical', 'Documentary',
  'Fantasy', 'Crime', 'Thriller', 'Mystery', 'Romance', 'Comedy', 'Action', 'Adventure', 'Children', 'Drama']

function rng(seed: number) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function paletteFor(genres: string[]): Palette {
  const main = PRIORITY.find((g) => genres.includes(g))
  return main ? PALETTES[main] : DEFAULT
}

function Art({ id, genres }: { id: number; genres: string[] }) {
  const [bg, mid, accent, ink] = paletteFor(genres)
  const r = rng(id * 2654435761)
  const kind = id % 5
  const gid = `g${id}`
  const cx = 30 + r() * 40
  const cy = 30 + r() * 25
  return (
    <svg viewBox="0 0 200 300" preserveAspectRatio="xMidYMid slice" className="poster-art" aria-hidden>
      <defs>
        <linearGradient id={`${gid}-bg`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor={bg} />
          <stop offset="1" stopColor={mid} stopOpacity="0.9" />
        </linearGradient>
        <radialGradient id={`${gid}-glow`} cx="0.5" cy="0" r="1">
          <stop offset="0" stopColor={accent} stopOpacity="0.55" />
          <stop offset="1" stopColor={accent} stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width="200" height="300" fill={`url(#${gid}-bg)`} />
      {kind === 0 && (
        <g>
          <circle cx={cx * 2} cy={cy * 3} r={48 + r() * 18} fill={accent} />
          {Array.from({ length: 7 }, (_, i) => (
            <rect key={i} x="0" y={cy * 3 + 8 + i * 9} width="200" height={3 + i * 0.6} fill={bg} />
          ))}
          <path d={`M0 ${230 - r() * 20} L${50 + r() * 30} ${170 + r() * 20} L${110 + r() * 20} ${215} L${150 + r() * 20} ${180 + r() * 20} L200 ${220} V300 H0Z`} fill={bg} />
        </g>
      )}
      {kind === 1 && (
        <g transform={`rotate(${-18 - r() * 20} 100 150)`}>
          {Array.from({ length: 9 }, (_, i) => (
            <rect key={i} x="-80" y={-40 + i * 44} width="360" height={14 + r() * 16}
              fill={i % 3 === 0 ? accent : mid} opacity={i % 3 === 0 ? 0.95 : 0.55} />
          ))}
        </g>
      )}
      {kind === 2 && (
        <g>
          {Array.from({ length: 6 }, (_, i) => (
            <circle key={i} cx={cx * 2} cy={cy * 3.4} r={120 - i * 19}
              fill={i % 2 === 0 ? mid : bg} opacity={0.9} />
          ))}
          <circle cx={cx * 2} cy={cy * 3.4} r={18} fill={accent} />
        </g>
      )}
      {kind === 3 && (
        <g>
          <rect x={14 + r() * 20} y={28 + r() * 30} width={110 + r() * 40} height={120 + r() * 40} fill={mid} />
          <rect x={110 + r() * 40} y={130 + r() * 40} width={36} height={36} fill={accent} />
          <rect x="14" y="214" width="172" height="3" fill={accent} />
          <circle cx={60 + r() * 60} cy={90 + r() * 30} r={22 + r() * 10} fill={bg} stroke={accent} strokeWidth="3" />
        </g>
      )}
      {kind === 4 && (
        <g>
          <path d={`M${80 + r() * 40} 0 L${10 + r() * 30} 260 L${170 + r() * 30} 260 Z`} fill={`url(#${gid}-glow)`} />
          <ellipse cx="100" cy="250" rx={70 + r() * 20} ry="14" fill={accent} opacity="0.35" />
          <rect x={92 + r() * 10} y={170} width="16" height="74" rx="8" fill={ink} opacity="0.85" />
          <circle cx={100 + r() * 10} cy={160} r="12" fill={ink} opacity="0.85" />
        </g>
      )}
      <rect width="200" height="300" fill={`url(#${gid}-glow)`} opacity="0.35" />
    </svg>
  )
}

interface Props {
  movie: Pick<Movie, 'id' | 'title' | 'year' | 'genres'>
  url?: string | null
  size?: 'xs' | 'sm' | 'md' | 'lg'
  showText?: boolean
}

export default function Poster({ movie, url, size = 'md', showText = true }: Props) {
  const [loaded, setLoaded] = useState(false)
  const [, , accent, ink] = paletteFor(movie.genres)
  const len = movie.title.length
  const longest = Math.max(...movie.title.split(/\s+/).map((w) => w.length))
  const titleSize = Math.min(len > 34 ? 0.72 : len > 22 ? 0.86 : len > 12 ? 1 : 1.18, 5.8 / Math.max(longest, 1))
  return (
    <div className={`poster poster-${size}`} style={{ ['--p-accent' as string]: accent, ['--p-ink' as string]: ink }}>
      <Art id={movie.id} genres={movie.genres} />
      {showText && (
        <div className="poster-text">
          <span className="poster-year">{movie.year ?? '—'}</span>
          <span className="poster-title" style={{ fontSize: `calc(var(--poster-title) * ${titleSize})` }}>
            {movie.title}
          </span>
          <span className="poster-credit">CINEMATCH PICTURES</span>
        </div>
      )}
      {url && (
        <img src={url} alt="" loading="lazy" className={`poster-img ${loaded ? 'is-loaded' : ''}`}
          onLoad={() => setLoaded(true)} />
      )}
      <div className="poster-grain" />
    </div>
  )
}
