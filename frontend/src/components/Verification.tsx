import type { CheckStatus, VerificationCheck } from '../api'
import { faceEngineName, MATCHERS, OCR_ENGINES } from '../engines'
import { percent } from '../format'
import type { FaceChecks } from '../useFaceChecks'
import type { useOcr } from '../useOcr'

type Status = CheckStatus

const MARK: Record<Status, string> = { pass: '✓', fail: '✗', review: '!', pending: '–' }

type Props = {
  ocr: ReturnType<typeof useOcr>
  faces: FaceChecks
}

const waiting = (label: string, detail: string): VerificationCheck =>
  ({ label, status: 'pending', detail, engine: null, notes: null })

/**
 * Everything about one person on one card, as the API judged it: the NID details, whether the face matches, and
 * whether a live person took part. Each check comes from the call that ran it. For research: not proof of identity.
 */
export function Verification({ ocr, faces }: Props) {
  const nidRead = ocr.nidRead ?? waiting('NID read', 'Extract the NID data')
  const faceMatch = faces.verification.faceMatch ?? waiting('Face match', 'Add your picture to compare faces')
  const realPicture =
    faces.verification.realPicture ?? waiting('Real picture', 'Add your picture for passive liveness')
  const livePerson = faces.verification.livePerson ?? waiting('Live person', 'Optional: start the live check')
  const checks = [nidRead, faceMatch, realPicture, livePerson]
  const fields = ocr.fields

  // The matcher the API based the face match on.
  const topId = MATCHERS.find((m) => m.id === faceMatch.engine)?.id
  const top = topId && faces.match[topId].data ? { id: topId, data: faces.match[topId].data } : null
  const passive = faces.passive.data
  const card = OCR_ENGINES.map((e) => ocr.runOf(e.id).data).find((d) => d !== null)

  // The checks come from three separate calls, so the page puts their statuses together.
  const [nid, match, real, live] = checks
  const liveness = [real.status, live.status].filter((s) => s !== 'pending')
  const overall: Status =
    match.status === 'fail' || real.status === 'fail' || live.status === 'fail'
      ? 'fail'
      : nid.status === 'pass' && match.status === 'pass' && liveness.length > 0 && liveness.every((s) => s === 'pass')
        ? 'pass'
        : checks.some((c) => c.status !== 'pending')
          ? 'review'
          : 'pending'
  const headline = {
    pass: 'Verified',
    fail: 'Not verified',
    review: 'Needs review',
    pending: 'Waiting for checks',
  }[overall]

  // What decided the verdict, named in the status itself.
  const failures = [
    ...(real.status === 'fail' ? ['Spoof'] : []),
    ...(match.status === 'fail' ? ['Different person'] : []),
    ...(live.status === 'fail' ? ['Live check failed'] : []),
  ]
  const unclear = checks.filter((c) => c.status === 'review').map((c) => `${c.label.toLowerCase()} unclear`)
  const status = overall === 'fail' ? `${headline} · ${failures.join(' · ')}` : headline

  // Before extraction, the face found on the NID by face matching stands in for the photo cut from it.
  const photo = card?.photo?.dataUrl ?? top?.data.idFace.dataUrl
  const selfieFace = top?.data.selfieFace.dataUrl ?? passive?.face.dataUrl

  return (
    <div className={`verification ${overall}`}>
      <div className="verification-head">
        <div className="verification-faces">
          {photo ? <img src={photo} alt="Photo from the NID" /> : <div className="empty">NID photo</div>}
          {selfieFace ? <img src={selfieFace} alt="Your face" /> : <div className="empty">Your face</div>}
        </div>
        <div className="verification-verdict">
          <span className={`verdict ${overall}`}>{status}</span>
          {top && (
            <span className="headline-number">
              Face match <strong>{top.data.matchPercentage.toFixed(1)}%</strong>{' '}
              <small className="muted">{faceEngineName(top.id)}</small>
            </span>
          )}
          {passive && (
            <span className="headline-number">
              Real <strong>{percent(passive.realProbability)}</strong>
              {!passive.live && <span className="bad"> Spoof (photo/screen)</span>}
            </span>
          )}
          {overall === 'review' && unclear.length > 0 && (
            <span className="reasons">Because: {unclear.join(', ')}</span>
          )}
          <small className="muted">For research only: not proof of identity.</small>
        </div>
      </div>

      <div className="verification-body">
        <ul className="checklist">
          {checks.map((c) => (
            <li key={c.label} className={c.status}>
              <span className="mark" aria-hidden>
                {MARK[c.status]}
              </span>
              <span>
                <strong>{c.label}</strong>
                <small>{c.detail}</small>
                {c.status !== 'pass' &&
                  c.notes?.map((n) => (
                    <small key={n} className="note">
                      {n}
                    </small>
                  ))}
              </span>
            </li>
          ))}
        </ul>

        {fields.length > 0 && (
          <dl className="nid-details">
            {fields.map((f) => (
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
    </div>
  )
}
