import type { ReactNode } from 'react'
import { totalAccuracy, type Expected } from '../accuracy'
import type { Best } from '../api'
import type { OcrColumn } from '../engines'
import { dateTime, megabytes, seconds, timeOnly } from '../format'

const ROWS = [
  ['confidence', 'Confidence'],
  ['time', 'Time'],
  ['at', 'Processed'],
  ['memory', 'Memory'],
  ['upscaled', 'Upscaling'],
  ['accuracy', 'Accuracy'],
  ['best', 'Best readings'],
] as const

type Cells = Partial<Record<(typeof ROWS)[number][0], ReactNode>>

type Props = {
  columns: OcrColumn[]
  expected: Expected
  best: Best
  /** Face checks that have a result, to include in the total time. */
  faceRuns: { name: string; ms: number }[]
  onOpen?: (tab: string) => void
}

function ocrCells({ id, data }: OcrColumn, expected: Expected, best: Best): Cells {
  if (!data) return {}
  const fieldCount = Object.keys(best.fields).length

  const visibleFields = data.fields.filter((f) => f.key !== 'spouseName')
  const read = visibleFields.filter((f) => f.value)
  const scored = read.flatMap((f) => (f.confidence === null ? [] : [f.confidence]))
  const confidence = scored.length ? scored.reduce((sum, c) => sum + c, 0) / scored.length : null
  const accuracy = totalAccuracy(visibleFields, expected)
  const { processPeakMb, workersPeakMb, gpuPeakMb } = data.memory

  return {
    confidence:
      confidence === null ? (
        read.length ? (
          <small title="Not reported by this engine">N/A</small>
        ) : (
          'No fields'
        )
      ) : (
        <>
          <strong>{confidence.toFixed(1)}%</strong> <small>({scored.length} fields)</small>
        </>
      ),
    time: (
      <>
        <strong>{seconds(data.ocrElapsedMs)}</strong> <small>OCR · {seconds(data.elapsedMs)} total</small>
      </>
    ),
    at: <strong title={dateTime(data.processedAt)}>{timeOnly(data.processedAt)}</strong>,
    memory: (
      <>
        <strong>{megabytes(processPeakMb)}</strong>
        {workersPeakMb !== null && (
          <>
            {' + '}
            <strong>{megabytes(workersPeakMb)}</strong> <small>OCR</small>
          </>
        )}
        {gpuPeakMb !== null && (
          <>
            {' + '}
            <strong>{megabytes(gpuPeakMb)}</strong> <small>GPU</small>
          </>
        )}
      </>
    ),
    upscaled: (() => {
      const { front, back, upscaler } = data.quality
      if (upscaler === 'off') return <small>Off</small>
      if (!front) return <small title="The image quality service did not answer">Not checked</small>
      const sides = [front, back].flatMap((q) => (q ? [q] : []))
      const ms = sides.reduce((sum, q) => sum + q.elapsedMs, 0)
      return front.after ? (
        <>
          <strong>
            {front.scale}× {front.model}
          </strong>{' '}
          <small>
            {front.before.width}→{front.after.width} px · {seconds(ms)}
          </small>
        </>
      ) : (
        <small>Not needed ({front.before.width} px)</small>
      )
    })(),
    best: fieldCount ? (
      <span className={best.engine === id ? 'good' : undefined}>
        <strong>
          {best.counts[id] ?? 0}/{fieldCount}
        </strong>{' '}
        <small>fields</small>
      </span>
    ) : (
      <span className="muted" title="Run two or more engines to compare them">
        –
      </span>
    ),
    accuracy: accuracy ? (
      <span className={accuracy.exact === accuracy.checked ? 'good' : undefined}>
        <strong>{accuracy.characters.toFixed(1)}%</strong>{' '}
        <small>
          ({accuracy.exact}/{accuracy.checked} exact)
        </small>
      </span>
    ) : (
      <span className="muted">–</span>
    ),
  }
}

export function Metrics({ columns, expected, best, faceRuns, onOpen }: Props) {
  const all = columns.map((c) => ({ id: c.id, name: c.name, title: c.label, hasData: !!c.data, cells: ocrCells(c, expected, best) }))
  const anyDone = all.some((c) => c.hasData)
  const anyMarked = columns.some((c) => c.data && totalAccuracy(c.data.fields, expected) !== null)

  const runs = [
    ...columns.flatMap((c) => (c.data ? [{ name: c.name, ms: c.data.elapsedMs }] : [])),
    ...faceRuns,
  ]
  const total = runs.reduce((sum, r) => sum + r.ms, 0)

  return (
    <>
      <div className="table-scroll">
        <table className="metrics ocr-metrics">
          <thead>
            <tr>
              <th>Metric</th>
              {all.map((c) => (
                <th key={c.id} className={best.engine === c.id ? 'best-engine' : undefined}>
                  {onOpen && c.hasData ? (
                    <button
                      type="button"
                      className="th-link"
                      title={`Open ${c.name} details`}
                      onClick={() => onOpen(c.id)}
                    >
                      {c.title} ↗
                    </button>
                  ) : (
                    c.title
                  )}
                  {best.engine === c.id && (
                    <span className="badge best" title="Best overall: most best readings (accuracy first, once marked)">
                      ★ Best
                    </span>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ROWS.map(([row, label]) => (
              <tr key={row}>
                <th scope="row">{label}</th>
                {row === 'accuracy' && anyDone && !anyMarked ? (
                  <td colSpan={all.length} className="mark-hint-cell">
                    <span className="mark-hint">
                      Not marked yet — click <strong>✓</strong> on an OCR reading or enter the <strong>Correct value</strong> below
                    </span>
                  </td>
                ) : (
                  all.map((c) => <td key={c.id}>{c.cells[row] ?? <span className="muted">–</span>}</td>)
                )}
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <th scope="row">Total time</th>
              <td colSpan={all.length}>
                {runs.length ? (
                  <span className="total-run">
                    <strong>{seconds(total)}</strong>{' '}
                    <small>({runs.map((r) => `${r.name} ${seconds(r.ms)}`).join(' + ')})</small>
                  </span>
                ) : (
                  <span className="muted">–</span>
                )}
              </td>
            </tr>
          </tfoot>
        </table>
      </div>
      <details className="notes">
        <summary>Notes on memory, confidence &amp; timing</summary>
        <p className="muted">
          Memory is the peak sampled during the request, for each engine’s whole service (loaded models included);
          Tesseract’s parallel processes are added up. Confidence scales differ between engines, so compare accuracy.
          PaddleOCR-VL, GLM-OCR, Qwen3-VL, MinerU and Chandra use generative models, which can write plausible text that is not
          on the card; where one reports confidence, it is token probability. Processing time excludes loading a model;
          the total includes it.
        </p>
      </details>
    </>
  )
}
