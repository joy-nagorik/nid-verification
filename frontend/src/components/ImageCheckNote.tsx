import type { ImageCheck } from '../imageCheck'

type Props = {
  check: ImageCheck | null
  /** "front" or "back", for the message. */
  side: string
}

/** What the quick check found in a chosen image: why it cannot be read, or what may make it less reliable. */
export function ImageCheckNote({ check, side }: Props) {
  if (!check) return null
  if (check.unusable.length > 0) {
    return (
      <p className="alert error" role="alert">
        This {side} image cannot be read: {check.unusable.join(', ')}. Take a sharper, well-lit photo, close enough that
        the card fills the frame.
      </p>
    )
  }
  return check.warnings.map((warning) => (
    <p key={warning} className="alert warn" title={`Checked in ${check.ms} ms`}>
      {warning}
    </p>
  ))
}
