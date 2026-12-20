import type { ReactNode } from 'react'
import type { BestPick, FaceDetection, FaceEngineId, MemoryUsage } from '../api'
import { DETECTORS, faceEngineName, LIVENESS_CHECKERS, LIVENESS_STEPS, MATCHERS } from '../engines'
import { dateTime, megabytes, percent, seconds, timeOnly } from '../format'
import type { FaceChecks, Truth } from '../useFaceChecks'
import { Preview } from './Preview'

type Column = {
  id: string
  name: string
  cells: Record<string, ReactNode>
  /** Why this library is the best of its kind; unset if it is not. */
  best?: string
}

/** Marks the column of the library the API picked as the best of its kind. */
function withBest<T extends Column>(columns: T[], pick: BestPick | null): T[] {
  return columns.map((c) => (c.id === pick?.id ? { ...c, best: pick.why } : c))
}

/** One kind of check, with a column for each library that has a result. */
function Comparison({ title, columns, rows, answer, truthUnset, warnings = [], className }: {
  title: string
  columns: Column[]
  rows: [key: string, label: string][]
  /** Where the user marks the ground truth. */
  answer?: ReactNode
  truthUnset?: boolean
  warnings?: string[]
  className?: string
}) {
  if (columns.length === 0) return null

  return (
    <div className={className ? `comparison ${className}` : 'comparison'}>
      <div className="title">
        <h4>{title}</h4>
        {answer}
      </div>
      {warnings.map((w) => (
        <p key={w} className="alert warn">
          {w}
        </p>
      ))}
      <div className="table-scroll">
        <table className="metrics">
          <thead>
            <tr>
              <th>Metric</th>
              {columns.map((c) => (
                <th key={c.id} className={c.best ? 'best-engine' : undefined}>
                  {c.name}
                  {c.best && (
                    <span className="badge best" title={c.best}>
                      ★ Best
                    </span>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(([key, label]) => (
              <tr key={key}>
                <th scope="row">{label}</th>
                {key === 'accuracy' && truthUnset ? (
                  <td colSpan={columns.length} className="mark-hint-cell">
                    <span className="mark-hint">Mark answer above to score</span>
                  </td>
                ) : (
                  columns.map((c) => (
                    <td key={c.id} className={c.best ? 'cell-best' : undefined}>
                      {c.cells[key] ?? <span className="muted">–</span>}
                    </td>
                  ))
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

const COMMON_ROWS: [string, string][] = [
  ['time', 'Time'],
  ['at', 'Processed'],
  ['memory', 'Memory'],
]

function common(result: { elapsedMs: number; processedAt: number; memory: MemoryUsage }) {
  return {
    time: <strong>{seconds(result.elapsedMs)}</strong>,
    at: <strong title={dateTime(result.processedAt)}>{timeOnly(result.processedAt)}</strong>,
    memory: <strong>{megabytes(result.memory.processPeakMb)}</strong>,
  }
}

function TruthToggle({ label, question, yesLabel, noLabel, value, onChange }: {
  label: string
  question: string
  yesLabel: string
  noLabel: string
  value: boolean | null
  onChange: (value: boolean | null) => void
}) {
  return (
    <div className="truth-toggle" role="group" aria-label={question} title={question}>
      <span className="truth-label">{label}</span>
      <button
        type="button"
        className={value === true ? 'truth-btn active yes' : 'truth-btn'}
        aria-pressed={value === true}
        onClick={() => onChange(value === true ? null : true)}
      >
        {yesLabel}
      </button>
      <button
        type="button"
        className={value === false ? 'truth-btn active no' : 'truth-btn'}
        aria-pressed={value === false}
        onClick={() => onChange(value === false ? null : false)}
      >
        {noLabel}
      </button>
    </div>
  )
}

/** Null `said` means the library did not decide. */
function judged(said: boolean | null, truth: boolean | null) {
  if (truth === null) return null
  if (said === null) return <span className="badge muted">Undecided</span>
  return said === truth ? <span className="badge good">✓ Correct</span> : <span className="badge bad">✗ Wrong</span>
}

/** A picture with the faces a detector found on it. */
function Found({ file, detection, alt, compact }: {
  file: File
  detection: FaceDetection
  alt: string
  compact?: boolean
}) {
  return (
    <div className={compact ? 'card-view found compact' : 'card-view found'}>
      <Preview file={file} alt={alt} />
      {detection.faces.map((face, i) => (
        <div key={i}>
          <div
            className="box photo"
            title={`${percent(face.confidence)} confidence`}
            style={{
              left: `${face.box.x * 100}%`,
              top: `${face.box.y * 100}%`,
              width: `${face.box.width * 100}%`,
              height: `${face.box.height * 100}%`,
            }}
          />
          {face.landmarks.map((p, j) => (
            <span key={j} className="landmark" style={{ left: `${p.x * 100}%`, top: `${p.y * 100}%` }} />
          ))}
        </div>
      ))}
    </div>
  )
}

type Props = {
  checks: FaceChecks
  nid: File | null
  selfie: File | null
  /** Show one library only. */
  only?: FaceEngineId
}

export function FaceResults({ checks, nid, selfie, only }: Props) {
  const { truth, setTruth } = checks
  const compact = only === undefined
  const shown = (id: FaceEngineId) => only === undefined || only === id
  const answer = (key: keyof Truth, label: string, question: string, yesLabel: string, noLabel: string) => (
    <TruthToggle
      label={label}
      question={question}
      yesLabel={yesLabel}
      noLabel={noLabel}
      value={truth[key]}
      onChange={(v) => setTruth((t) => ({ ...t, [key]: v }))}
    />
  )

  const matches = MATCHERS.flatMap(({ id, name }) => {
    const data = shown(id) ? checks.match[id].data : null
    return data ? [{ id, name, data }] : []
  })

  const detectionRuns = new Map<string, { nid: FaceDetection | null; selfie: FaceDetection | null; ms: number }>()
  const unranked: Column[] = DETECTORS.flatMap(({ id }) => {
    const data = shown(id) ? checks.detect[id].data : null
    if (!data) return []
    const runs = [
      { label: 'NID', result: data.idImage },
      { label: 'yours', result: data.selfie },
    ].flatMap(({ label, result }) => (result ? [{ label, result }] : []))
    detectionRuns.set(id, {
      nid: data.idImage,
      selfie: data.selfie,
      ms: runs.reduce((sum, r) => sum + r.result.elapsedMs, 0),
    })
    const inline = (value: (r: FaceDetection) => ReactNode) => (
      <span className="inline-runs">
        {runs.map(({ label, result }, i) => (
          <span key={label}>
            {i > 0 && <span className="sep"> · </span>}
            <strong>{value(result)}</strong> <small>{label}</small>
          </span>
        ))}
      </span>
    )

    return [
      {
        id,
        name: faceEngineName(id),
        cells: {
          images: (nid && data.idImage) || (selfie && data.selfie) ? (
            <div className="detect-thumbs">
              {nid && data.idImage && (
                <Found file={nid} detection={data.idImage} alt="Faces on the NID" compact={compact} />
              )}
              {selfie && data.selfie && (
                <Found file={selfie} detection={data.selfie} alt="Faces on your picture" compact={compact} />
              )}
            </div>
          ) : null,
          idImage: nid && data.idImage && (
            <Found file={nid} detection={data.idImage} alt="Faces on the NID" compact={compact} />
          ),
          selfie: selfie && data.selfie && (
            <Found file={selfie} detection={data.selfie} alt="Faces on your picture" compact={compact} />
          ),
          faces: inline((r) => r.faces.length),
          matched: (() => {
            const own = id in checks.match ? checks.match[id as keyof typeof checks.match].data : null
            if (own) return <strong>{own.matchPercentage.toFixed(1)}%</strong>
            if (matches.length === 0) return '–'
            return (
              <span className="inline-runs">
                {matches.map((m, i) => (
                  <span key={m.id}>
                    {i > 0 && <span className="sep"> · </span>}
                    <strong>{m.data.matchPercentage.toFixed(1)}%</strong> <small>{m.name}</small>
                  </span>
                ))}
              </span>
            )
          })(),
          confidence: inline((r) => (r.faces[0] ? percent(r.faces[0].confidence) : 'none')),
          width: inline((r) => (r.faces[0] ? `${r.faces[0].widthPx} px` : '–')),
          time: inline((r) => seconds(r.elapsedMs)),
          at: <strong title={dateTime(data.processedAt)}>{timeOnly(data.processedAt)}</strong>,
          memory: <strong>{megabytes(Math.max(...runs.map((r) => r.result.memory.processPeakMb)))}</strong>,
        },
      },
    ]
  })

  const detections = withBest(unranked, checks.best.detector)

  const verdicts = { match: 'Same person', uncertain: 'Uncertain: review', no_match: 'Different person' }
  const matchColumns: Column[] = withBest(matches.map(({ id, name, data }) => ({
    id,
    name,
    cells: {
      result: (
        <div className={`score ${data.verdict}`}>
          <strong>{data.matchPercentage.toFixed(1)}%</strong>
          <span>{verdicts[data.verdict]}</span>
          <meter min={0} max={100} value={data.matchPercentage} aria-label="Match percentage" />
        </div>
      ),
      faces: (
        <div className="thumbs">
          <img src={data.idFace.dataUrl} alt="Face from the NID" />
          <img src={data.selfieFace.dataUrl} alt="Face from your picture" />
        </div>
      ),
      similarity: (
        <>
          <strong>{data.similarity.toFixed(3)}</strong>{' '}
          <small>
            (≥{data.matchThreshold} same, ≤{data.noMatchThreshold} diff)
          </small>
        </>
      ),
      confidence: (
        <>
          <strong>{percent(data.idFace.detectionConfidence)}</strong> <small>NID · </small>
          <strong>{percent(data.selfieFace.detectionConfidence)}</strong> <small>yours</small>
        </>
      ),
      ...common(data),
      accuracy: judged(data.verdict === 'uncertain' ? null : data.verdict === 'match', truth.samePerson),
    },
  })), checks.best.matcher)

  const passive = shown('minifasnet') ? checks.passive.data : null
  const actives = LIVENESS_CHECKERS.flatMap(({ id }) => {
    const data = shown(id) ? checks.active[id].data : null
    return data ? [{ id, data }] : []
  })
  // Both libraries judge the same frames, so the steps are the same and in the order performed.
  const activeSteps = actives[0]?.data.steps.map((s) => s.id) ?? []
  const activeColumns = withBest(
    actives.map(({ id, data }) => ({
      id,
      name: faceEngineName(id),
      cells: {
        result: data.passed ? <span className="good">Passed</span> : <span className="bad">Failed</span>,
        ...Object.fromEntries(
          data.steps.map((s) => [
            s.id,
            <div key={s.id} className="step">
              {s.dataUrl && <img src={s.dataUrl} alt={LIVENESS_STEPS[s.id].label} />}
              <div>
                <span className={s.passed ? 'good' : 'bad'}>{s.passed ? 'Passed' : 'Failed'}</span>
                <small>{s.detail}</small>
              </div>
            </div>,
          ]),
        ),
        ...common(data),
        accuracy: judged(data.passed, truth.cameraLive),
      },
    })),
    checks.best.active,
  )

  const pending = [
    ...DETECTORS.map((e) => ({ id: e.id, task: checks.detect[e.id], kind: 'detection' })),
    ...MATCHERS.map((e) => ({ id: e.id, task: checks.match[e.id], kind: 'matching' })),
    { id: 'minifasnet' as const, task: checks.passive, kind: 'passive liveness' },
    ...LIVENESS_CHECKERS.map((e) => ({ id: e.id, task: checks.active[e.id], kind: 'active liveness' })),
  ].filter((p) => shown(p.id))
  const busy = pending.find((p) => p.task.busy)
  const empty = detections.length === 0 && matchColumns.length === 0 && !passive && actives.length === 0

  return (
    <>
      {busy && (
        <p className="muted" aria-live="polite">
          {busy.kind === 'active liveness' ? 'Checking the camera frames…' : 'Running the selected face libraries…'}
        </p>
      )}
      {pending.map(
        (p) =>
          p.task.error && (
            <p key={`${p.kind}-${p.id}`} className="alert error">
              {faceEngineName(p.id)} {p.kind}: {p.task.error}
            </p>
          ),
      )}
      {empty && !busy && (
        <p className="muted">
          {only === 'faceaisharp'
            ? 'Add the pictures and click “Run face checks”, or start the live check, to see results.'
            : 'Add the pictures and click “Run face checks” to see results.'}
        </p>
      )}

      <div className={compact ? 'face-cards' : undefined}>
        <Comparison
          className={compact ? 'face-card' : undefined}
          title="Face matching"
          answer={answer('samePerson', 'Same person?', 'Really the same person?', 'Yes', 'No')}
          truthUnset={truth.samePerson === null}
          columns={matchColumns}
          warnings={matches.flatMap(({ id, data }) => data.warnings.map((w) => `${faceEngineName(id)}: ${w}`))}
          rows={[
            ['result', 'Result'],
            ['faces', 'Faces'],
            ['similarity', 'Cosine sim.'],
            ['confidence', 'Detection'],
            ...COMMON_ROWS,
            ['accuracy', 'Accuracy'],
          ]}
        />

        <Comparison
          className={compact ? 'face-card' : undefined}
          title="Passive liveness"
          answer={answer('selfieLive', 'Live person?', 'Is your picture of a live person?', 'Real', 'Spoof')}
          truthUnset={truth.selfieLive === null}
          warnings={passive?.warnings}
          columns={
            passive
              ? [
                  {
                    id: 'minifasnet',
                    name: faceEngineName('minifasnet'),
                    cells: {
                      result: passive.live ? (
                        <span className="good">Real face</span>
                      ) : (
                        <span className="bad">Spoof (photo/screen)</span>
                      ),
                      faces: (
                        <div className="thumbs">
                          <img src={passive.face.dataUrl} alt="Face that was checked" />
                        </div>
                      ),
                      probability: <strong>{percent(passive.realProbability)}</strong>,
                      confidence: (
                        <>
                          <strong>{percent(passive.face.detectionConfidence)}</strong> <small>detection</small>
                        </>
                      ),
                      ...common(passive),
                      accuracy: judged(passive.live, truth.selfieLive),
                    },
                  },
                ]
              : []
          }
          rows={[
            ['result', 'Result'],
            ['faces', 'Face'],
            ['probability', 'Real prob.'],
            ['confidence', 'Detection'],
            ...COMMON_ROWS,
            ['accuracy', 'Accuracy'],
          ]}
        />

        <Comparison
          className={compact ? 'face-card' : undefined}
          title="Active liveness"
          answer={answer('cameraLive', 'Live person?', 'Was a live person at the camera?', 'Yes', 'No')}
          truthUnset={truth.cameraLive === null}
          columns={activeColumns}
          rows={[
            ['result', 'Result'],
            // In the order they were performed.
            ...activeSteps.map((id): [string, string] => [id, LIVENESS_STEPS[id].label]),
            ...COMMON_ROWS,
            ['accuracy', 'Accuracy'],
          ]}
        />

        <Comparison
          className={compact ? 'face-card face-card-wide' : undefined}
          title="Face detection"
          columns={detections}
          rows={[
            ...(compact
              ? nid || selfie
                ? [['images', 'Detected'] as [string, string]]
                : []
              : [
                  ...(nid ? [['idImage', 'NID image'] as [string, string]] : []),
                  ...(selfie ? [['selfie', 'Your picture'] as [string, string]] : []),
                ]),
            ['faces', 'Faces'],
            ['matched', 'Matched'],
            ['confidence', 'Confidence'],
            ['width', 'Face width'],
            ...COMMON_ROWS,
          ]}
        />
      </div>

      {!empty && (
        <details className="notes">
          <summary>Notes on thresholds, detectors &amp; memory</summary>
          <p className="muted">
            Matching: each model has its own thresholds, so compare verdicts rather than raw similarity (percentage is
            a display scale, not a probability). Active liveness checks the person at the camera, not identity against
            the uploaded picture. Detectors receive pictures as uploaded without rotation; widths are in analysed pixels.
            Memory is the peak of the library’s whole service process; MediaPipe, YuNet, InsightFace and MiniFASNet
            share one process, so their memory figures cannot be compared with each other.
          </p>
        </details>
      )}
    </>
  )
}
