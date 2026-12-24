import { useEffect, useState } from 'react'
import { getHealth, type Health, type OcrEngineId } from './api'

const RETRY_MS = 5000

/**
 * What is wrong with the services the page uses: the chosen OCR engines, the face libraries and the quality check. An
 * offered OCR engine that is not chosen is not a problem. Libraries that share a service report the same problem,
 * which is shown once.
 */
export function healthProblems(health: Health | null, ocr: OcrEngineId[]): string[] {
  if (!health) return []
  const services = [...health.ocr.filter((e) => ocr.includes(e.id)), ...health.face, health.quality]
  return [...new Set(services.flatMap((s) => (s.available ? [] : [s.error ?? 'A service is unavailable.'])))]
}

/** Polls until every service is up (EasyOCR takes a while to load its models). */
export function useHealth() {
  const [health, setHealth] = useState<Health | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let stopped = false
    let timer: number | undefined

    async function check() {
      let ok = false
      try {
        const result = await getHealth()
        if (stopped) return
        ok = result.ok
        setHealth(result)
        setError(null)
      } catch (e) {
        if (stopped) return
        setError(e instanceof Error ? e.message : String(e))
      }
      if (!ok) timer = window.setTimeout(() => void check(), RETRY_MS)
    }

    void check()
    return () => {
      stopped = true
      window.clearTimeout(timer)
    }
  }, [])

  return { health, error }
}
