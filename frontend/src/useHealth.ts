import { useEffect, useState } from 'react'
import { getHealth, type Health } from './api'

const RETRY_MS = 5000

/** Polls until every service is up (EasyOCR takes a while to load its models). */
export function useHealth() {
  const [health, setHealth] = useState<Health | null>(null)
  const [problems, setProblems] = useState<string[]>([])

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
        // Libraries that share a service report the same problem, which is shown once.
        const errors = [...result.ocr, ...result.face, result.quality].flatMap((s) =>
          s.available ? [] : [s.error ?? 'A service is unavailable.'],
        )
        setProblems([...new Set(errors)])
      } catch (e) {
        if (stopped) return
        setProblems([e instanceof Error ? e.message : String(e)])
      }
      if (!ok) timer = window.setTimeout(() => void check(), RETRY_MS)
    }

    void check()
    return () => {
      stopped = true
      window.clearTimeout(timer)
    }
  }, [])

  return { health, problems }
}
