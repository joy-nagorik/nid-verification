import type { NidField } from './api'

/** Correct values entered by the user, by field key. */
export type Expected = Record<string, string>

export type FieldScore = {
  exact: boolean
  /** Character errors (edit distance) and the length of the correct value. */
  errors: number
  length: number
}

export function normalize(key: string, value: string) {
  const text = value.normalize('NFC').trim().replace(/\s+/g, ' ').toLocaleUpperCase()
  return key === 'nidNumber' ? text.replace(/[ -]/g, '') : text
}

/** Levenshtein distance between two lists of characters. */
function distance(a: string[], b: string[]) {
  let previous = Array.from({ length: b.length + 1 }, (_, j) => j)
  for (let i = 1; i <= a.length; i++) {
    const row = [i]
    for (let j = 1; j <= b.length; j++) {
      row[j] = Math.min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1))
    }
    previous = row
  }
  return previous[b.length]
}

/** Null until the correct value has been entered. */
export function scoreField(field: NidField, expected: string | undefined): FieldScore | null {
  const truth = normalize(field.key, expected ?? '')
  if (!truth) return null
  const read = normalize(field.key, field.value ?? '')
  const characters = [...truth]
  return { exact: read === truth, errors: distance([...read], characters), length: characters.length }
}

// Rounds down, so an imperfect result never shows as 100%.
const percent = (errors: number, length: number) => Math.floor(Math.max(0, 1 - errors / length) * 1000) / 10

export const characterAccuracy = (score: FieldScore) => percent(score.errors, score.length)

export function totalAccuracy(fields: NidField[], expected: Expected) {
  const scores = fields.map((f) => scoreField(f, expected[f.key])).filter((s) => s !== null)
  if (scores.length === 0) return null
  return {
    checked: scores.length,
    exact: scores.filter((s) => s.exact).length,
    characters: percent(
      scores.reduce((sum, s) => sum + s.errors, 0),
      scores.reduce((sum, s) => sum + s.length, 0),
    ),
  }
}
