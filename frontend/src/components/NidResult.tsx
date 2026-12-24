import { useState } from 'react'
import type { NidExtraction, NormalizedBox, SideQuality, TextLine } from '../api'
import { seconds } from '../format'

export function Overlay({ box, kind, title }: { box: NormalizedBox; kind: string; title: string }) {
  return (
    <div
      className={`box ${kind}`}
      title={title}
      style={{
        left: `${box.x * 100}%`,
        top: `${box.y * 100}%`,
        width: `${box.width * 100}%`,
        height: `${box.height * 100}%`,
      }}
    />
  )
}

export function TextOverlay({ line }: { line: TextLine }) {
  const title = line.confidence === null ? line.text : `${line.text} (${Math.round(line.confidence)}%)`
  return <Overlay box={line.box} kind="text" title={title} />
}

/** What the image quality service measured on one side, and what it did. */
export function QualityRow({ side, quality }: { side: string; quality: SideQuality }) {
  const { before, after } = quality
  return (
    <tr>
      <th scope="row">{side}</th>
      <td>
        {before.width}×{before.height}
        {after && (
          <>
            {' → '}
            <strong>
              {after.width}×{after.height}
            </strong>
          </>
        )}
      </td>
      <td>{after ? `${quality.scale}× ${quality.model}` : 'not needed'}</td>
      <td title="Variance of the Laplacian at 1000 px wide; under 60 is blurry">
        {before.sharpness.toFixed(0)}
        {after && ` → ${after.sharpness.toFixed(0)}`}
      </td>
      <td>{before.brightness.toFixed(0)}</td>
      <td>{before.contrast.toFixed(0)}</td>
      <td>{seconds(quality.elapsedMs)}</td>
    </tr>
  )
}

export function NidResult({ result }: { result: NidExtraction }) {
  const [copied, setCopied] = useState(false)
  const [showBoxes, setShowBoxes] = useState(true)

  const json = JSON.stringify(
    Object.fromEntries(result.fields.filter((f) => f.value).map((f) => [f.key, f.value])),
    null,
    2,
  )

  return (
    <div className="result">
      {result.warnings.map((w) => (
        <p key={w} className="alert warn">
          {w}
        </p>
      ))}

      <div className="columns">
        <div>
          <div className="title">
            <h3>Text data</h3>
            <button
              type="button"
              className="secondary small"
              onClick={() => void navigator.clipboard.writeText(json).then(() => setCopied(true))}
            >
              {copied ? 'Copied' : 'Copy JSON'}
            </button>
          </div>
          <table>
            <thead>
              <tr>
                <th>Field</th>
                <th>Value</th>
                <th title="The engine’s confidence for the line; – if it reports none">Conf.</th>
              </tr>
            </thead>
            <tbody>
              {result.fields
                .filter((f) => f.key !== 'spouseName')
                .map((f) => (
                  <tr key={f.key}>
                    <th scope="row">{f.label}</th>
                    <td>
                      {f.value ?? <span className="muted">not found</span>}
                      {f.value && (!f.valid || f.needsReview) && (
                        <span className="tag" title={f.reviewReason ?? undefined}>
                          check
                        </span>
                      )}
                    </td>
                    <td>{f.value && f.confidence !== null ? `${Math.round(f.confidence)}%` : '–'}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>

        <div className="crops">
          <h3>Images</h3>
          <figure>
            {result.photo ? <img src={result.photo.dataUrl} alt="Photo cut from the NID" /> : <div className="empty">not found</div>}
            <figcaption>Photo</figcaption>
          </figure>
          <figure>
            {result.signature ? (
              <img src={result.signature.dataUrl} alt="Signature cut from the NID" />
            ) : (
              <div className="empty">not found</div>
            )}
            <figcaption>Signature</figcaption>
          </figure>
        </div>

        <div className="regions">
          <div className="title">
            <h3>Detected regions</h3>
            <label className="check" title="Blue: text, green: photo, orange: signature">
              <input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} />
              Boxes
            </label>
          </div>
          {result.lines.length === 0 && (
            <p className="muted">{result.engine.name} did not report text positions, so only images are outlined.</p>
          )}
          <div className="card-view">
            <img src={result.card.dataUrl} alt="Processed NID card" />
            {showBoxes && (
              <>
                {result.lines.map((line, i) => (
                  <TextOverlay key={i} line={line} />
                ))}
                {result.photo && <Overlay box={result.photo.box} kind="photo" title="Photo" />}
                {result.signature && <Overlay box={result.signature.box} kind="signature" title="Signature" />}
              </>
            )}
          </div>
          <details>
            <summary>Raw OCR text</summary>
            <pre>{result.rawText || '(nothing recognised)'}</pre>
          </details>
          {result.back && (
            <>
              <h3>Back</h3>
              <div className="card-view">
                <img src={result.back.card.dataUrl} alt="Back of the NID card" />
                {showBoxes &&
                  result.back.lines.map((line, i) => <TextOverlay key={i} line={line} />)}
              </div>
              <details>
                <summary>Raw OCR text (back)</summary>
                <pre>{result.back.rawText || '(nothing recognised)'}</pre>
              </details>
            </>
          )}
          {(result.quality.front || result.quality.back) && (
            <>
              <h3>Image quality</h3>
              <div className="table-scroll">
                <table className="metrics">
                  <thead>
                    <tr>
                      <th>Side</th>
                      <th>Size</th>
                      <th>Upscaled</th>
                      <th>Sharpness</th>
                      <th>Brightness</th>
                      <th>Contrast</th>
                      <th>Time</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.quality.front && <QualityRow side="Front" quality={result.quality.front} />}
                    {result.quality.back && <QualityRow side="Back" quality={result.quality.back} />}
                  </tbody>
                </table>
              </div>
            </>
          )}
          <p className="muted">Processed in {(result.elapsedMs / 1000).toFixed(1)} s</p>
        </div>
      </div>
    </div>
  )
}
