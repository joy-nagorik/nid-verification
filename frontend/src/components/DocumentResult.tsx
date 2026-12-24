import { useState } from 'react'
import type { CheckStatus, DocumentExtraction, DocumentResponse, VerificationCheck } from '../api'
import { seconds } from '../format'
import { QualityRow, TextOverlay } from './NidResult'

const MARK: Record<CheckStatus, string> = { pass: '✓', fail: '✗', review: '!', pending: '–' }

function Checks({ checks }: { checks: VerificationCheck[] }) {
  return (
    <ul className="checklist">
      {checks.map((c) => (
        <li key={c.label} className={c.status}>
          <span className="mark" aria-hidden>
            {MARK[c.status]}
          </span>
          <span>
            <strong>{c.label}</strong>
            <small>{c.detail}</small>
          </span>
        </li>
      ))}
    </ul>
  )
}

/** What one engine read: its fields, and each page with the text boxes it found. */
function EngineReading({ result, best }: { result: DocumentExtraction; best: boolean }) {
  const [showBoxes, setShowBoxes] = useState(true)
  const [copied, setCopied] = useState(false)
  const json = JSON.stringify(
    Object.fromEntries(result.fields.filter((f) => f.value).map((f) => [f.key, f.value])),
    null,
    2,
  )
  const checked = result.pages.filter((p) => p.quality)

  return (
    <div className="doc-engine">
      <div className="title">
        <h3>
          {result.engine.name}
          {result.engine.version && <small className="muted"> {result.engine.version}</small>}
          {best && <span className="badge best"> ★ Best</span>}
        </h3>
        <span className="row">
          <label className="check" title="Text found by the engine">
            <input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} />
            Boxes
          </label>
          <button
            type="button"
            className="secondary small"
            onClick={() => void navigator.clipboard.writeText(json).then(() => setCopied(true))}
          >
            {copied ? 'Copied' : 'Copy JSON'}
          </button>
        </span>
      </div>
      {result.warnings.map((w) => (
        <p key={w} className="alert warn">
          {w}
        </p>
      ))}
      <div className="doc-columns">
        <div>
          <table>
            <thead>
              <tr>
                <th>Field</th>
                <th>Value</th>
                <th title="The engine’s confidence for the line; – if it reports none">Conf.</th>
              </tr>
            </thead>
            <tbody>
              {result.fields.map((f) => (
                <tr key={f.key}>
                  <th scope="row">{f.label}</th>
                  <td>
                    {f.value ?? <span className="muted">not found</span>}
                    {f.value && !f.valid && <span className="tag">check</span>}
                  </td>
                  <td>{f.value && f.confidence !== null ? `${Math.round(f.confidence)}%` : '–'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted">
            Read in {seconds(result.ocrElapsedMs)}
            {result.loadMs > 0 && ` + ${seconds(result.loadMs)} model load`} · request {seconds(result.elapsedMs)}
            {result.recognized.length > 0 && ` · looks like it: ${result.recognized.slice(0, 4).join(', ')}`}
          </p>
        </div>
        <div className="doc-pages">
          {result.pages.map((page, i) => (
            <figure key={i}>
              <div className="card-view">
                <img src={page.image.dataUrl} alt={`Page ${i + 1} as ${result.engine.name} read it`} />
                {showBoxes && page.lines.map((line, j) => <TextOverlay key={j} line={line} />)}
              </div>
              <figcaption>Page {i + 1}</figcaption>
              <details>
                <summary>Raw OCR text</summary>
                <pre>{page.rawText || '(nothing recognised)'}</pre>
              </details>
            </figure>
          ))}
          {checked.length > 0 && (
            <div className="table-scroll">
              <table className="metrics">
                <thead>
                  <tr>
                    <th>Page</th>
                    <th>Size</th>
                    <th>Upscaled</th>
                    <th>Sharpness</th>
                    <th>Brightness</th>
                    <th>Contrast</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  {result.pages.map((page, i) =>
                    page.quality ? <QualityRow key={i} side={`Page ${i + 1}`} quality={page.quality} /> : null,
                  )}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

/**
 * A KYC document as the API read it: whether it was read and whether its name matches the NID, the chosen value
 * of each field, then every engine's own reading. For research: not proof of a document's authenticity.
 */
export function DocumentResult({ response }: { response: DocumentResponse }) {
  return (
    <div className="result">
      <div className="doc-summary">
        <Checks checks={[response.documentRead, response.nameMatch]} />
        {response.fields.length > 0 && (
          <dl className="nid-details">
            {response.fields.map((f) => (
              <div key={f.key}>
                <dt>{f.label}</dt>
                <dd>
                  {f.value ?? <span className="muted">not read</span>}
                  {f.source && (
                    <small className="source" title={f.why}>
                      {f.source}
                    </small>
                  )}
                </dd>
              </div>
            ))}
          </dl>
        )}
      </div>
      {response.engines.map((run) =>
        run.result ? (
          <EngineReading key={run.id} result={run.result} best={response.best.engine === run.id} />
        ) : (
          <p key={run.id} className={run.status === 'error' ? 'alert error' : 'alert warn'}>
            {run.name} {run.status === 'skipped' ? 'skipped' : 'failed'}: {run.message}
          </p>
        ),
      )}
      <p className="muted">
        Processed in {seconds(response.elapsedMs)}. For research only: not proof that a document is genuine.
      </p>
    </div>
  )
}
