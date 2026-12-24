import { useCallback, useState } from 'react'
import type { Health, OcrEngineId } from './api'

const STORAGE_KEY = 'nidverify.ocrEngines'

function stored(): OcrEngineId[] | null {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null')
    return Array.isArray(value) && value.every((v) => typeof v === 'string') ? (value as OcrEngineId[]) : null
  } catch {
    return null
  }
}

/**
 * The OCR engines chosen on the page, from those the API offers (its health check lists them). At first they are the
 * API's defaults (OCR_ENGINES in its .env); a choice is remembered in this browser. They run in the API's order.
 */
export function useOcrEngines(health: Health | null) {
  const [chosen, setChosen] = useState<OcrEngineId[] | null>(stored)
  const offered = health?.ocr ?? []
  const defaults = offered.filter((e) => health?.selected.ocr.includes(e.id)).map((e) => e.id)
  const selected = chosen === null ? defaults : offered.filter((e) => chosen.includes(e.id)).map((e) => e.id)

  const toggle = useCallback(
    (id: OcrEngineId) => {
      const next = selected.includes(id) ? selected.filter((e) => e !== id) : [...selected, id]
      setChosen(next)
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
      } catch {
        // Not remembered (storage blocked); the choice still holds on this page.
      }
    },
    [selected],
  )

  const reset = useCallback(() => {
    setChosen(null)
    try {
      localStorage.removeItem(STORAGE_KEY)
    } catch {
      // Nothing was remembered.
    }
  }, [])

  const isDefault = selected.length === defaults.length && selected.every((id) => defaults.includes(id))
  return { offered, defaults, selected, toggle, reset, isDefault }
}

export type OcrEngineChoice = ReturnType<typeof useOcrEngines>
