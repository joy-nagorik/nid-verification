import { useEffect, useRef, useState } from 'react'

/** Opens a camera into the returned video element and closes it when the component goes away. */
export function useCamera(facing: 'user' | 'environment', deviceId = '') {
  const videoRef = useRef<HTMLVideoElement>(null)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const [ready, setReady] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    let stream: MediaStream | null = null

    async function start() {
      setReady(false)
      setError(null)
      if (!navigator.mediaDevices?.getUserMedia) {
        setError('The camera needs a secure page (localhost or HTTPS).')
        return
      }
      try {
        const opened = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: facing } }),
            width: { ideal: 1920 },
            height: { ideal: 1080 },
          },
        })
        if (cancelled) {
          opened.getTracks().forEach((t) => t.stop())
          return
        }
        stream = opened
        if (videoRef.current) videoRef.current.srcObject = opened
        // Device names are only available after permission is granted.
        const all = await navigator.mediaDevices.enumerateDevices()
        if (!cancelled) setDevices(all.filter((d) => d.kind === 'videoinput'))
      } catch (e) {
        if (cancelled) return
        const denied = e instanceof DOMException && e.name === 'NotAllowedError'
        setError(
          denied
            ? 'Camera permission was denied. Allow it in the browser address bar and try again.'
            : 'No usable camera was found.',
        )
      }
    }

    void start()
    return () => {
      cancelled = true
      stream?.getTracks().forEach((t) => t.stop())
    }
  }, [facing, deviceId])

  return { videoRef, devices, error, ready: ready && !error, onLoadedData: () => setReady(true) }
}

/** The current video frame as a JPEG, scaled down to at most `maxWidth`. */
export function grabFrame(video: HTMLVideoElement, quality: number, maxWidth = Infinity) {
  const scale = Math.min(1, maxWidth / video.videoWidth)
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(video.videoWidth * scale)
  canvas.height = Math.round(video.videoHeight * scale)
  // The preview may be mirrored with CSS, but the saved picture is not (text must stay readable).
  canvas.getContext('2d')!.drawImage(video, 0, 0, canvas.width, canvas.height)
  return new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', quality))
}
