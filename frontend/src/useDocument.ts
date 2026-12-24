import { useCallback, useEffect, useRef, useState } from 'react'
import { runDocument, type DocumentResponse, type DocumentType, type OcrEngineId } from './api'

/**
 * One KYC document: its pages, and the API's answer once read. Changing the pages drops the old answer, and a
 * running request for them.
 */
export function useDocument(type: DocumentType) {
  const [pages, setPageList] = useState<File[]>([])
  const [response, setResponse] = useState<DocumentResponse | null>(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const current = useRef<AbortController | null>(null)

  const reset = useCallback(() => {
    current.current?.abort()
    current.current = null
    setResponse(null)
    setRunning(false)
    setError(null)
  }, [])

  const setPages = useCallback(
    (next: File[]) => {
      reset()
      setPageList(next)
    },
    [reset],
  )

  /** `nid`: the NID's names, to compare with the document's; null if the NID was not read. */
  const start = useCallback(
    async (engines: OcrEngineId[], nid: Record<string, string> | null) => {
      reset()
      const controller = new AbortController()
      current.current = controller
      setRunning(true)
      try {
        const answer = await runDocument(type, pages, engines, nid, controller.signal)
        if (!controller.signal.aborted) setResponse(answer)
      } catch (e) {
        if (!controller.signal.aborted) setError(e instanceof Error ? e.message : String(e))
      } finally {
        if (!controller.signal.aborted) setRunning(false)
      }
    },
    [pages, reset, type],
  )

  useEffect(() => () => current.current?.abort(), [])

  return { type, pages, setPages, response, running, error, start }
}

export type DocumentState = ReturnType<typeof useDocument>
