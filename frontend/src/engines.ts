import type {
  DetectorId,
  FaceEngineId,
  LivenessCheckerId,
  LivenessStep,
  MatcherId,
  NidExtraction,
  OcrEngineHealth,
  OcrEngineId,
} from './api'

export const DETECTORS: { id: DetectorId; name: string }[] = [
  { id: 'faceaisharp', name: 'FaceAiSharp (SCRFD)' },
  { id: 'mediapipe', name: 'MediaPipe' },
  { id: 'yunet', name: 'YuNet' },
]

export const MATCHERS: { id: MatcherId; name: string }[] = [
  { id: 'faceaisharp', name: 'ArcFace (FaceAiSharp)' },
  { id: 'insightface', name: 'InsightFace' },
]

/** Check the camera frames of the live check. */
export const LIVENESS_CHECKERS: { id: LivenessCheckerId; name: string }[] = [
  { id: 'faceaisharp', name: 'FaceAiSharp' },
  { id: 'face-landmarker', name: 'MediaPipe Face Landmarker' },
]

/** Every face library, one entry each, in the order of their tabs. */
export const FACE_ENGINES: { id: FaceEngineId; name: string }[] = [
  { id: 'faceaisharp', name: 'FaceAiSharp' },
  { id: 'mediapipe', name: 'MediaPipe' },
  { id: 'yunet', name: 'YuNet' },
  { id: 'insightface', name: 'InsightFace' },
  { id: 'minifasnet', name: 'MiniFASNet' },
  { id: 'face-landmarker', name: 'MediaPipe Face Landmarker' },
]

export const faceEngineName = (id: FaceEngineId) => FACE_ENGINES.find((e) => e.id === id)!.name

export const LIVENESS_STEPS: Record<LivenessStep, { label: string; instruction: string }> = {
  straight: { label: 'Look straight', instruction: 'Look straight at the camera' },
  blink: { label: 'Blink', instruction: 'Blink once or twice' },
  turn_left: { label: 'Turn left', instruction: 'Turn your head to your left, then back' },
  turn_right: { label: 'Turn right', instruction: 'Turn your head to your right, then back' },
}

/** Names of the OCR engines. The page chooses which run, from those the API offers; they run in the API's order. */
export const OCR_ENGINES: { id: OcrEngineId; name: string }[] = [
  { id: 'jonaki', name: 'Jonaki 3' },
  { id: 'orus', name: 'Orus OCR' },
  { id: 'indra', name: 'Indra OCR' },
  { id: 'ocrianano1', name: 'OCRia-nano' },
  { id: 'paddleocr-vl', name: 'PaddleOCR-VL' },
  { id: 'tesseract', name: 'Tesseract OCR' },
  { id: 'easyocr', name: 'EasyOCR' },
  { id: 'glm-ocr', name: 'GLM-OCR' },
  { id: 'qwen3-vl', name: 'Qwen3-VL-2B' },
  { id: 'qwen3-vl-4b', name: 'Qwen3-VL-4B' },
  { id: 'qwen3-vl-4b-mlx', name: 'Qwen3-VL-4B MLX' },
  { id: 'mineru', name: 'MinerU' },
  { id: 'chandra', name: 'Chandra OCR' },
]

/** Everything the screen needs to know about one OCR engine. */
export type OcrColumn = {
  id: OcrEngineId
  name: string
  /** Name with version, once the service has reported it. */
  label: string
  health: OcrEngineHealth | undefined
  data: NidExtraction | null
  busy: boolean
  error: string | null
  /** Why the API did not run this engine. */
  skipped: string | null
}
