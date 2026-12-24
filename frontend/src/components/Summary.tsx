import { useState } from 'react'
import { characterAccuracy, scoreField, type Expected } from '../accuracy'
import type { BestReading, NidField } from '../api'
import { DETECTORS, faceEngineName, LIVENESS_CHECKERS, MATCHERS, type OcrColumn } from '../engines'
import type { FaceChecks } from '../useFaceChecks'
import type { useOcr } from '../useOcr'
import { FaceResults } from './FaceResults'
import { Metrics } from './Metrics'
import { Verification } from './Verification'

type Props = {
  columns: OcrColumn[]
  /** The API's answer for the OCR engines, with its pick across them. */
  ocr: ReturnType<typeof useOcr>
  extracting: boolean
  faces: FaceChecks
  nid: File | null
  selfie: File | null
  expected: Expected
  onExpected: (key: string, value: string) => void
  onClearExpected: () => void
  onOpen: (tab: string) => void
}

function Reading({ field, expected, engine, best, onConfirm }: {
  field: NidField
  expected: string | undefined
  engine: string
  /** Set if this engine holds the best reading of the field. */
  best: BestReading | undefined
  onConfirm: (value: string) => void
}) {
  const score = scoreField(field, expected)
  const isExact = score?.exact === true

  return (
    <div className="reading">
      <div className="value">{field.value ?? <span className="muted">not found</span>}</div>
      <div className="reading-meta">
        <span className="meta-left">
          {field.value && field.confidence !== null && (
            <span className="conf" title="Engine confidence">
              {Math.round(field.confidence)}%
            </span>
          )}
          {field.value && (!field.valid || field.needsReview) && (
            <span className="tag" title={field.reviewReason ?? undefined}>
              check
            </span>
          )}
          {best && (
            <span
              className="badge best"
              title={
                best.checked
                  ? 'Closest to the correct value'
                  : `Best reading: ${best.engines.length} of ${best.readBy} engines read this`
              }
            >
              ★ Best{!best.checked && best.readBy > 1 && ` ${best.engines.length}/${best.readBy}`}
            </span>
          )}
          {score && (
            <span
              className={isExact ? 'badge good' : 'badge bad'}
              title={isExact ? 'Matches ground truth' : `${score.errors} character difference(s)`}
            >
              {isExact ? '✓ Exact' : `${characterAccuracy(score).toFixed(1)}%`}
            </span>
          )}
        </span>
        {field.value && (
          <button
            type="button"
            className={isExact ? 'mark-btn active' : 'mark-btn'}
            aria-pressed={isExact}
            aria-label={`Mark ${field.label} from ${engine} as correct`}
            title={isExact ? 'Marked as correct value' : 'Mark this value as correct'}
            onClick={() => onConfirm(field.value ?? '')}
          >
            ✓
          </button>
        )}
      </div>
    </div>
  )
}

/** Every result on one screen, with the OCR engines side by side; the other tabs hold the full details. */
export function Summary({ columns, ocr, extracting, faces, nid, selfie, expected, onExpected, onClearExpected, onOpen }: Props) {
  const done = columns.filter((c) => c.data)
  // The photo and signature come from the face service, so they are the same for every engine.
  const card = done[0]?.data
  const fields = (card?.fields ?? []).filter((f) => f.key !== 'spouseName')
  const warnings = [...new Set(done.flatMap((c) => c.data?.warnings.map((w) => `${c.name}: ${w}`) ?? []))]
  const markedCount = fields.filter((f) => (expected[f.key] ?? '').trim() !== '').length
  const best = ocr.best
  // The best readings were picked with the correct values sent; typing changes only the accuracy shown.
  const unsent = fields.some((f) => (expected[f.key] ?? '').trim() !== (ocr.sent[f.key] ?? '').trim())
  const [copied, setCopied] = useState(false)
  const bestJson = JSON.stringify(
    Object.fromEntries(Object.entries(best.fields).map(([key, b]) => [key, b.value])),
    null,
    2,
  )

  const faceRuns = [
    ...DETECTORS.flatMap(({ id }) => {
      const data = faces.detect[id].data
      const ms = (data?.idImage?.elapsedMs ?? 0) + (data?.selfie?.elapsedMs ?? 0)
      return data ? [{ name: `${faceEngineName(id)} detection`, ms }] : []
    }),
    ...MATCHERS.flatMap(({ id }) => {
      const data = faces.match[id].data
      return data ? [{ name: `${faceEngineName(id)} matching`, ms: data.elapsedMs }] : []
    }),
    ...(faces.passive.data ? [{ name: 'MiniFASNet', ms: faces.passive.data.elapsedMs }] : []),
    ...LIVENESS_CHECKERS.flatMap(({ id }) => {
      const data = faces.active[id].data
      return data ? [{ name: `${faceEngineName(id)} active liveness`, ms: data.elapsedMs }] : []
    }),
  ]

  return (
    <>
      <div className="summary-block first">
        <div className="title">
          <h3>Verification</h3>
        </div>
        <Verification ocr={ocr} faces={faces} />
      </div>

      <Metrics columns={columns} expected={expected} best={best} faceRuns={faceRuns} onOpen={onOpen} />

      <div className="summary-block">
        <div className="title nid-header">
          <div className="nid-title-left">
            <h3>NID data</h3>
            {card && (card.photo || card.signature) && (
              <div className="inline-crops">
                {card.photo && <img src={card.photo.dataUrl} alt="Photo cut from the NID" title="Extracted photo" />}
                {card.signature && (
                  <img src={card.signature.dataUrl} alt="Signature cut from the NID" title="Extracted signature" />
                )}
              </div>
            )}
          </div>
          {card && (
            <div className="mark-toolbar">
              <span className="mark-status">
                Marked <strong>{markedCount}/{fields.length}</strong>
              </span>
              <span className="muted">
                {unsent
                  ? 'Click “Extract data” again to pick the best readings with these values'
                  : 'Click ✓ on a reading or type correct value'}
              </span>
              {Object.keys(best.fields).length > 0 && (
                <button
                  type="button"
                  className="secondary small"
                  title="The best reading of each field, as JSON"
                  onClick={() => void navigator.clipboard.writeText(bestJson).then(() => setCopied(true))}
                >
                  {copied ? 'Copied' : 'Copy best JSON'}
                </button>
              )}
              {markedCount > 0 && (
                <button type="button" className="secondary small" onClick={onClearExpected}>
                  Clear marks
                </button>
              )}
            </div>
          )}
        </div>

        {extracting && (
          <p className="muted" aria-live="polite">
            Reading card with {columns.find((c) => c.busy)?.name ?? 'the next engine'}…
          </p>
        )}
        {warnings.map((w) => (
          <p key={w} className="alert warn">
            {w}
          </p>
        ))}

        {card ? (
          <div className="table-scroll nid-scroll">
            <table className="fields">
              <thead>
                <tr>
                  <th className="col-field">Field</th>
                  <th className="col-truth">Correct value</th>
                  {done.map((c) => (
                    <th key={c.id} className={best.engine === c.id ? 'col-engine best-engine' : 'col-engine'}>
                      <button
                        type="button"
                        className="th-link"
                        title={`Open ${c.name} full details`}
                        onClick={() => onOpen(c.id)}
                      >
                        {c.name} ↗
                      </button>
                      {best.engine === c.id && (
                        <span className="badge best" title="Best overall: most best readings (accuracy first, once marked)">
                          ★ Best overall
                        </span>
                      )}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {fields.map((field) => {
                  const truthValue = expected[field.key] ?? ''
                  return (
                    <tr key={field.key}>
                      <th scope="row" className="col-field">
                        {field.label}
                      </th>
                      <td className="col-truth">
                        <div className="truth-input">
                          <input
                            type="text"
                            aria-label={`Correct value for ${field.label}`}
                            placeholder={field.key === 'dateOfBirth' ? 'yyyy-mm-dd' : 'Type or click ✓'}
                            value={truthValue}
                            onChange={(e) => onExpected(field.key, e.target.value)}
                          />
                          {truthValue && (
                            <button
                              type="button"
                              className="clear-btn"
                              aria-label={`Clear ${field.label}`}
                              title="Clear"
                              onClick={() => onExpected(field.key, '')}
                            >
                              ×
                            </button>
                          )}
                        </div>
                      </td>
                      {done.map((c) => {
                        const reading = c.data?.fields.find((f) => f.key === field.key)
                        const score = reading ? scoreField(reading, truthValue) : null
                        const bestHere = best.fields[field.key]?.engines.includes(c.id) ? best.fields[field.key] : undefined
                        const cellClass = score
                          ? score.exact ? 'cell-exact' : 'cell-mismatch'
                          : bestHere ? 'cell-best' : undefined
                        return (
                          <td key={c.id} className={cellClass}>
                            {reading && (
                              <Reading
                                field={reading}
                                engine={c.name}
                                expected={truthValue}
                                best={bestHere}
                                onConfirm={(value) => onExpected(field.key, value)}
                              />
                            )}
                          </td>
                        )
                      })}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        ) : (
          !extracting && <p className="muted">Click “Extract data” to see the text and images.</p>
        )}
      </div>

      <div className="summary-block">
        <div className="title">
          <h3>Face checks</h3>
        </div>
        <FaceResults checks={faces} nid={nid} selfie={selfie} />
      </div>
    </>
  )
}
