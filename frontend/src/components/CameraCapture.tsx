import { useState } from 'react'
import { grabFrame, useCamera } from '../useCamera'

type Props = {
  facing: 'user' | 'environment'
  onCapture: (file: File) => void
  onClose: () => void
}

export function CameraCapture({ facing, onCapture, onClose }: Props) {
  const [deviceId, setDeviceId] = useState('')
  const { videoRef, devices, error, ready, onLoadedData } = useCamera(facing, deviceId)

  async function capture() {
    const video = videoRef.current
    if (!video?.videoWidth) return
    const blob = await grabFrame(video, 0.95)
    if (blob) onCapture(new File([blob], `camera-${Date.now()}.jpg`, { type: 'image/jpeg' }))
  }

  return (
    <div className="camera">
      {error ? (
        <p className="alert error">{error} Upload a file instead.</p>
      ) : (
        <video
          ref={videoRef}
          className={facing === 'user' ? 'mirrored' : undefined}
          autoPlay
          playsInline
          muted
          onLoadedData={onLoadedData}
        />
      )}
      <div className="row">
        <button type="button" onClick={() => void capture()} disabled={!ready}>
          Take picture
        </button>
        <button type="button" className="secondary" onClick={onClose}>
          Cancel
        </button>
        {devices.length > 1 && (
          <select aria-label="Camera" value={deviceId} onChange={(e) => setDeviceId(e.target.value)}>
            <option value="">Default camera</option>
            {devices.map((d, i) => (
              <option key={d.deviceId} value={d.deviceId}>
                {d.label || `Camera ${i + 1}`}
              </option>
            ))}
          </select>
        )}
      </div>
    </div>
  )
}
