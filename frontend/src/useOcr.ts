import { useCallback, useEffect, useRef, useState } from 'react'
import type { Expected } from './accuracy'
import { runOcr, type Best, type NidExtraction, type OcrEngineId, type OcrResponse } from './api'

/** What the API reported about one engine. */
export type EngineRun = {
  data: NidExtraction | null
  busy: boolean
  error: string | null
  /** Why the API did not run this engine. */
  skipped: string | null
}

const NO_BEST: Best = { fields: {}, engine: null, counts: {} }

/**
 * Has the API read the card with the chosen engines and shows its answer: every engine's result, the best
 * readings and whether the NID was read. Correct values go with the request and decide the best readings.
 */
export function useOcr() {
  const [response, setResponse] = useState<OcrResponse | null>(null)
  // The engines shown as busy while the API reads; the API decides which run.
  const [pending, setPending] = useState<OcrEngineId[]>([])
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // The correct values the shown answer was picked with.
  const [sent, setSent] = useState<Expected>({})
  const current = useRef<AbortController | null>(null)

  const reset = useCallback(() => {
    current.current?.abort()
    current.current = null
    setResponse(null)
    setPending([])
    setRunning(false)
    setError(null)
    setSent({})
  }, [])

  const start = useCallback(
    async (front: File, back: File | null, engines: OcrEngineId[], expected: Expected) => {
      reset()
      const controller = new AbortController()
      current.current = controller
      setPending(engines)
      setRunning(true)
      try {
        const answer = await runOcr(front, back, engines, expected, controller.signal)
        if (controller.signal.aborted) return
        setResponse(answer)
        setSent(expected)
      } catch (e) {
        if (!controller.signal.aborted) setError(e instanceof Error ? e.message : String(e))
      } finally {
        if (!controller.signal.aborted) {
          setPending([])
          setRunning(false)
        }
      }
    },
    [reset],
  )

  useEffect(() => () => current.current?.abort(), [])

  const runOf = (id: OcrEngineId): EngineRun => {
    const run = response?.engines.find((e) => e.id === id)
    return {
      data: run?.result ?? null,
      busy: pending.includes(id),
      error: run?.status === 'error' ? run.message : null,
      skipped: run?.status === 'skipped' ? (run.message ?? 'Skipped') : null,
    }
  }

  return {
    /** The engines of the running or last request, in order; empty before the first. */
    ids: pending.length > 0 ? pending : (response?.engines.map((e) => e.id) ?? []),
    runOf,
    best: response?.best ?? NO_BEST,
    fields: response?.fields ?? [],
    nidRead: response?.nidRead ?? null,
    sent,
    running,
    error,
    start,
    reset,
  }
}
