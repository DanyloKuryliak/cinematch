export type ModelId = 'als' | 'genres' | 'popular'

export interface Movie {
  id: number
  title: string
  original_title: string | null
  raw_title: string
  year: number | null
  genres: string[]
  popularity: number
  is_long_tail: boolean
  in_model: boolean
  tmdb_id: number | null
  imdb_id: string | null
}

export interface RecItem extends Movie {
  rank: number
  score: number
  relative_score: number
  because: { id: number; title: string } | null
  shared_genres: string[]
}

export interface RecResult {
  model: ModelId
  items: RecItem[]
  fallback_to_popular: boolean
  picked_without_model: number[]
  mmr_lambda: number | null
}

export interface CompareResult {
  als: RecResult
  genres: RecResult
  popular: RecResult
  overlap: { als_genres: number; als_popular: number; genres_popular: number }
}

export interface Persona {
  id: string
  name: string
  tagline: string
  movies: Movie[]
}

export interface Meta {
  genres: { id: string; label: string }[]
  year_min: number
  year_max: number
  mmr_lambda: number | null
  train_cutoff: string | null
  model_settings: Record<string, number | boolean | null>
  counts: { movies: number; movies_in_model: number; ratings: number; users: number; tags: number }
  models: { id: ModelId; label: string; about: string; metric_key: string }[]
  personas: Persona[]
  posters_enabled: boolean
}

export interface MetricRow {
  id: string
  label: string
  recall_at_10: number
  ndcg_at_10: number
  ild: number
  long_tail_share: number
  coverage: number
  n_users: number
}

export interface Metrics {
  models: MetricRow[]
  mmr_curve: { lambda: number; ndcg_at_10: number; ild: number }[]
}

export interface Filters {
  genres: string[]
  year_from: number | null
  year_to: number | null
  hidden_gems: boolean
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: init?.body ? { 'Content-Type': 'application/json' } : undefined,
  })
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  return res.json() as Promise<T>
}

export const api = {
  meta: () => call<Meta>('/api/meta'),
  metrics: () => call<Metrics>('/api/metrics'),
  search: (q: string, signal?: AbortSignal) =>
    call<Movie[]>(`/api/search?q=${encodeURIComponent(q)}&n=12`, { signal }),
  movies: (ids: number[]) => call<Movie[]>(`/api/movies?ids=${ids.join(',')}`),
  recommend: (body: { picked: number[]; model: ModelId; mmr_lambda: number | null; filters: Filters }) =>
    call<RecResult>('/api/recommend', { method: 'POST', body: JSON.stringify(body) }),
  compare: (body: { picked: number[]; mmr_lambda: number | null; filters: Filters }) =>
    call<CompareResult>('/api/compare', { method: 'POST', body: JSON.stringify(body) }),
  posters: (ids: number[]) =>
    call<Record<string, string | null>>('/api/posters', { method: 'POST', body: JSON.stringify({ ids }) }),
}

export const GENRE_UK: Record<string, string> = {
  Action: 'Бойовик', Adventure: 'Пригоди', Animation: 'Анімація', Children: 'Дитячий',
  Comedy: 'Комедія', Crime: 'Кримінал', Documentary: 'Документальний', Drama: 'Драма',
  Fantasy: 'Фентезі', 'Film-Noir': 'Нуар', Horror: 'Жахи', IMAX: 'IMAX', Musical: 'Мюзикл',
  Mystery: 'Детектив', Romance: 'Романтика', 'Sci-Fi': 'Фантастика', Thriller: 'Трилер',
  War: 'Воєнний', Western: 'Вестерн',
}

export const genreUk = (g: string) => GENRE_UK[g] ?? g

export const fmt = (n: number) => n.toLocaleString('uk-UA')

export function plural(n: number, one: string, few: string, many: string) {
  const m10 = n % 10
  const m100 = n % 100
  if (m10 === 1 && m100 !== 11) return one
  if (m10 >= 2 && m10 <= 4 && (m100 < 10 || m100 >= 20)) return few
  return many
}
