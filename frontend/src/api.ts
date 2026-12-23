export type NormalizedBox = { x: number; y: number; width: number; height: number }

export type NidField = {
  key: string
  label: string
  value: string | null
  /** Null if the engine does not report one. */
  confidence: number | null
  valid: boolean
}

export type TextLine = { text: string; confidence: number | null; box: NormalizedBox }

export type ExtractedImage = { dataUrl: string; box: NormalizedBox }

export type MemoryUsage = { processPeakMb: number; workersPeakMb: number | null; gpuPeakMb: number | null }

export type OcrEngineId =
  | 'tesseract'
  | 'jonaki'
  | 'orus'
  | 'easyocr'
  | 'paddleocr-vl'
  | 'glm-ocr'
  | 'qwen3-vl'
  | 'mineru'
  | 'chandra'

/** Chosen by the API. */
export type Upscaler = 'fsrcnn' | 'edsr' | 'lanczos' | 'off'

/** How good an image is for OCR. Sharpness under 60 is blurry. */
export type ImageQuality = {
  width: number
  height: number
  sharpness: number
  brightness: number
  contrast: number
  issues: string[]
}

export type SideQuality = {
  before: ImageQuality
  /** Null if the image was not enlarged. */
  after: ImageQuality | null
  scale: number
  model: string | null
  reason: string
  elapsedMs: number
}

/** When the browser received a result (milliseconds since 1970). */
type Received = { processedAt: number }

export type NidExtraction = Received & {
  engine: { id: OcrEngineId; name: string; version: string | null }
  fields: NidField[]
  rawText: string
  lines: TextLine[]
  card: { dataUrl: string; width: number; height: number }
  photo: ExtractedImage | null
  signature: ExtractedImage | null
  /** The back of the card, read for the address only. Null if no back image was sent. */
  back: { card: { dataUrl: string; width: number; height: number }; rawText: string; lines: TextLine[] } | null
  warnings: string[]
  elapsedMs: number
  ocrElapsedMs: number
  memory: MemoryUsage
  /** Null sides were not checked (upscaling off, no back, or the service failed). */
  quality: { upscaler: Upscaler; front: SideQuality | null; back: SideQuality | null }
}

export type FaceInfo = {
  dataUrl: string
  detectionConfidence: number
  faceWidthPx: number
  facesDetected: number
}

export type FaceMatch = Received & {
  similarity: number
  matchPercentage: number
  verdict: 'match' | 'uncertain' | 'no_match'
  matchThreshold: number
  noMatchThreshold: number
  idFace: FaceInfo
  selfieFace: FaceInfo
  warnings: string[]
  elapsedMs: number
  memory: MemoryUsage
}

export type DetectorId = 'faceaisharp' | 'mediapipe' | 'yunet'
export type MatcherId = 'faceaisharp' | 'insightface'
export type LivenessCheckerId = 'faceaisharp' | 'face-landmarker'
export type FaceEngineId = DetectorId | MatcherId | LivenessCheckerId | 'minifasnet'

export type NormalizedPoint = { x: number; y: number }

export type FaceRegion = {
  box: NormalizedBox
  confidence: number
  widthPx: number
  landmarks: NormalizedPoint[]
}

export type FaceDetection = { faces: FaceRegion[]; elapsedMs: number; memory: MemoryUsage }

/** One detector's results for both pictures; null for a picture that was not given. */
export type DetectionRun = Received & { idImage: FaceDetection | null; selfie: FaceDetection | null }

export type PassiveLiveness = Received & {
  live: boolean
  realProbability: number
  face: FaceInfo
  warnings: string[]
  elapsedMs: number
  memory: MemoryUsage
}

export type LivenessStep = 'straight' | 'blink' | 'turn_left' | 'turn_right'

export type CameraFrame = { step: LivenessStep; blob: Blob }

export type ActiveLiveness = Received & {
  passed: boolean
  steps: {
    id: LivenessStep
    passed: boolean
    detail: string
    frames: number
    framesWithFace: number
    dataUrl: string | null
  }[]
  elapsedMs: number
  memory: MemoryUsage
}

export type FaceEngineHealth = {
  id: FaceEngineId
  name: string
  available: boolean
  version: string | null
  model: string | null
  runtime: string | null
  error: string | null
}

export type OcrEngineHealth = {
  id: OcrEngineId
  name: string
  available: boolean
  version: string | null
  model: string | null
  languages: string[]
  error: string | null
  /** Where the model runs: "cpu", or a GPU, which the API does not use. */
  device: string
  /** The API will run this engine: its service is up and it can run on this CPU. */
  runnable: boolean
  /** Why the API skips this engine; null if it is runnable. */
  skipReason: string | null
}

/** The reading the API chose for one field, and the engines that read it. */
export type BestReading = {
  value: string
  engines: OcrEngineId[]
  /** How many engines read this field at all. */
  readBy: number
  /** Chosen by the correct value the user entered, not by agreement. */
  checked: boolean
}

/** The API's pick across engines. */
export type Best = {
  /** By field key; empty until two engines have results. */
  fields: Record<string, BestReading>
  /** The best engine overall; null until two engines have results. */
  engine: OcrEngineId | null
  /** Number of best readings each engine holds. */
  counts: Partial<Record<OcrEngineId, number>>
}

/** What one selected model did in a request. */
export type ModelRun<Id extends string, T> = {
  id: Id
  name: string
  /** "skipped": the API cannot run it on its CPU. */
  status: 'done' | 'skipped' | 'error'
  /** Null unless done. */
  result: T | null
  /** Why it was skipped, or the error. */
  message: string | null
}

export type CheckStatus = 'pass' | 'fail' | 'review' | 'pending'

/** One line of the verification summary, as the API judged it. */
export type VerificationCheck = {
  label: string
  status: CheckStatus
  detail: string
  /** The library the result comes from. */
  engine: string | null
  /** The library's own warnings, which often explain a failure. */
  notes: string[] | null
}

/** The library that did best of those run, and why. */
export type BestPick = { id: string; why: string }

/** The value the verification uses for one NID field, and where it comes from. */
export type ChosenField = { key: string; label: string; value: string | null; source: string; why: string }

export type OcrResponse = {
  engines: ModelRun<OcrEngineId, NidExtraction>[]
  best: Best
  fields: ChosenField[]
  nidRead: VerificationCheck
  elapsedMs: number
}

export type FaceResponse = {
  detection: ModelRun<DetectorId, DetectionRun>[]
  matching: ModelRun<MatcherId, FaceMatch>[]
  passive: ModelRun<'minifasnet', PassiveLiveness> | null
  bestDetector: BestPick | null
  bestMatcher: BestPick | null
  faceMatch: VerificationCheck
  realPicture: VerificationCheck
  elapsedMs: number
}

export type LivenessResponse = {
  checkers: ModelRun<LivenessCheckerId, ActiveLiveness>[]
  best: BestPick | null
  livePerson: VerificationCheck
  elapsedMs: number
}

/** The models the API runs, as its .env selects them. The web app does not choose. */
export type SelectedModels = {
  ocr: OcrEngineId[]
  upscaler: Upscaler
  detectors: DetectorId[]
  matchers: MatcherId[]
  passive: 'minifasnet' | null
  checkers: LivenessCheckerId[]
}

/** Only the selected models are listed. */
export type Health = {
  ok: boolean
  ocr: OcrEngineHealth[]
  face: FaceEngineHealth[]
  quality: { available: boolean; name: string | null; version: string | null; models: string[]; error: string | null }
  selected: SelectedModels
}

// The dev server forwards /api to VITE_API_BASE_URL (frontend/.env); a server's nginx forwards it to the API.
const apiBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim() || 'http://localhost:5198'
const unreachable = import.meta.env.DEV
  ? `Could not reach the API. Is the backend running on ${apiBaseUrl}? (VITE_API_BASE_URL in frontend/.env)`
  : 'Could not reach the API. Is the backend running?'

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(url, init)
  } catch (error) {
    if (init?.signal?.aborted) throw error
    throw new Error(unreachable, { cause: error })
  }

  const body = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(body?.detail ?? body?.title ?? unreachable)
  }
  return body as T
}

export const getHealth = () => request<Health>('/api/health')

function post<T>(url: string, form: FormData, signal: AbortSignal) {
  return request<T>(url, { method: 'POST', body: form, signal })
}

/** Marks each result with the time the browser received it. */
function received<R extends { result: object | null }>(runs: R[]): R[] {
  const processedAt = Date.now()
  return runs.map((r) => (r.result ? { ...r, result: { ...r.result, processedAt } } : r))
}

/**
 * Has the API read the card with the engines its .env selects, one after another. It skips those that cannot run
 * on its CPU, picks the best reading of each field (closest to `expected` where given) and checks the NID was read.
 */
export async function runOcr(front: File, back: File | null, expected: Record<string, string>, signal: AbortSignal) {
  const form = new FormData()
  form.append('image', front)
  if (back) form.append('back', back)
  form.append('expected', JSON.stringify(expected))
  const response = await post<OcrResponse>('/api/ocr', form, signal)
  return { ...response, engines: received(response.engines) }
}

/** Has the API run the face libraries its .env selects on the pictures it is given and judge the face match. */
export async function runFaceChecks(
  request: {
    idImage: File | null
    selfie: File | null
    /** Whether the two pictures really show the same person; null if not said. */
    samePerson: boolean | null
  },
  signal: AbortSignal,
) {
  const form = new FormData()
  if (request.idImage) form.append('idImage', request.idImage)
  if (request.selfie) form.append('selfie', request.selfie)
  if (request.samePerson !== null) form.append('samePerson', String(request.samePerson))
  const response = await post<FaceResponse>('/api/face', form, signal)
  const [passive] = response.passive ? received([response.passive]) : [null]
  return { ...response, detection: received(response.detection), matching: received(response.matching), passive }
}

/** Has the API check the camera frames of the live check with the libraries its .env selects. */
export async function runLiveCheck(
  frames: CameraFrame[],
  /** Whether a live person really was at the camera; null if not said. */
  cameraLive: boolean | null,
  signal: AbortSignal,
) {
  const form = new FormData()
  frames.forEach((frame, i) => form.append('frames', frame.blob, `${i}.jpg`))
  form.append('steps', frames.map((f) => f.step).join(','))
  if (cameraLive !== null) form.append('cameraLive', String(cameraLive))
  const response = await post<LivenessResponse>('/api/liveness', form, signal)
  return { ...response, checkers: received(response.checkers) }
}
