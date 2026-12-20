import { useEffect, useRef, useState } from 'react'
import type { CameraFrame, LivenessStep } from '../api'
import { LIVENESS_STEPS } from '../engines'
import { grabFrame, useCamera } from '../useCamera'

const GET_READY_MS = 1500
const FRAME_GAP_MS = 80
// A blink takes a fraction of a second, so frames are close together. The service accepts 200.
const FRAMES: Record<LivenessStep, number> = { straight: 25, blink: 44, turn_left: 44, turn_right: 44 }
const FRAME_WIDTH = 640

type Props = {
  onDone: (frames: CameraFrame[]) => void
  onClose: () => void
}

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

/** Looking straight first, then the other actions in a random order, so they are harder to prepare. */
function plan(): LivenessStep[] {
  const actions: LivenessStep[] = ['blink', 'turn_left', 'turn_right']
  for (let i = actions.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[actions[i], actions[j]] = [actions[j], actions[i]]
  }
  return ['straight', ...actions]
}

/** Asks the person to act in front of the camera and records what they do. */
export function LiveCheck({ onDone, onClose }: Props) {
  const { videoRef, error, ready, onLoadedData } = useCamera('user')
  const [prompt, setPrompt] = useState<{ text: string; recording: boolean } | null>(null)
  const open = useRef(true)

  useEffect(() => {
    open.current = true
    return () => {
      open.current = false
    }
  }, [])

  async function record() {
    const steps = plan()
    const shots: { step: LivenessStep; blob: Promise<Blob | null> }[] = []
    for (const [index, step] of steps.entries()) {
      const text = `${index + 1} of ${steps.length}: ${LIVENESS_STEPS[step].instruction}`
      setPrompt({ text, recording: false })
      await wait(GET_READY_MS)
      setPrompt({ text, recording: true })
      for (let i = 0; i < FRAMES[step]; i++) {
        const video = videoRef.current
        if (!open.current || !video?.videoWidth) return
        shots.push({ step, blob: grabFrame(video, 0.8, FRAME_WIDTH) })
        await wait(FRAME_GAP_MS)
      }
    }
    const frames = await Promise.all(shots.map(async ({ step, blob }) => ({ step, blob: await blob })))
    if (open.current) onDone(frames.filter((f): f is CameraFrame => f.blob !== null))
  }

  return (
    <div className="camera">
      {error ? (
        <p className="alert error">{error}</p>
      ) : (
        <video ref={videoRef} className="mirrored" autoPlay playsInline muted onLoadedData={onLoadedData} />
      )}
      <p className={prompt?.recording ? 'prompt recording' : 'prompt'} aria-live="assertive">
        {prompt ? (
          <>
            <small>{prompt.recording ? 'Recording. Do it now:' : 'Get ready:'}</small>
            {prompt.text}
          </>
        ) : (
          <small>You will be asked to look straight, blink and turn your head. It takes about 20 seconds.</small>
        )}
      </p>
      <div className="row">
        <button type="button" onClick={() => void record()} disabled={!ready || prompt !== null}>
          Begin
        </button>
        <button type="button" className="secondary" onClick={onClose}>
          Cancel
        </button>
      </div>
    </div>
  )
}
