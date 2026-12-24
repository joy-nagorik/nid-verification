/**
 * A quick check, in the browser, of whether a photo of the card can be read: before it is uploaded, in well under a
 * second. It measures what the server's quality check measures (services/image-quality/app/quality.py), with the same
 * limits for blur, light and contrast, so those warnings match the ones the result shows later.
 */

// Below this width it warns. The server warns at 1000 px for engines that need large text (Tesseract), but the
// vision-language models read small cards: on the sample cards Qwen3-VL-4B read cards 337 to 402 px wide right but
// for a letter here and there, and made real mistakes only below 300 px.
export const SMALL_WIDTH = 300
// The server's limits: below (or above) these it warns.
export const BLURRY = 60
export const DARK = 60
export const BRIGHT = 235
export const LOW_CONTRAST = 30

// Unusable: worse than every sample card that was read. Of those, the narrowest was 236 px wide and the least sharp
// measured 17, and none was darker than 100, brighter than 249 or flatter than 30 in contrast.
export const UNUSABLE_WIDTH = 200
export const UNUSABLE_SHARPNESS = 10
export const UNUSABLE_DARK = 30
export const UNUSABLE_BRIGHT = 250
export const UNUSABLE_CONTRAST = 12

/** Sharpness is measured at this width, so that it does not depend on the size of the upload. */
const MEASURE_WIDTH = 1000

export type Measures = {
  /** Variance of the Laplacian at MEASURE_WIDTH; higher is sharper. */
  sharpness: number
  /** Mean grey level, 0 to 255. */
  brightness: number
  /** Standard deviation of the grey levels. */
  contrast: number
}

export type ImageCheck = Measures & {
  width: number
  height: number
  /** Reasons it cannot be read: extraction waits for a better photo. */
  unusable: string[]
  /** It can be read, but less reliably. */
  warnings: string[]
  ms: number
}

/**
 * The measures of RGBA pixels (as from getImageData). Grey is BT.601, as OpenCV converts it; the Laplacian is the
 * 3x3 kernel OpenCV uses by default, with the border reflected.
 */
export function measure(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number): Measures {
  const n = width * height
  const grey = new Float64Array(n)
  let sum = 0
  for (let i = 0; i < n; i++) {
    const g = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]
    grey[i] = g
    sum += g
  }
  const mean = sum / n
  let squares = 0
  for (let i = 0; i < n; i++) squares += (grey[i] - mean) ** 2

  // Reflect 101 (OpenCV's default border): index -1 is 1, index n is n - 2.
  const at = (x: number, y: number) => {
    const rx = x < 0 ? -x : x >= width ? 2 * width - x - 2 : x
    const ry = y < 0 ? -y : y >= height ? 2 * height - y - 2 : y
    return grey[ry * width + rx]
  }
  let lapSum = 0
  let lapSquares = 0
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const v = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4 * grey[y * width + x]
      lapSum += v
      lapSquares += v * v
    }
  }
  const lapMean = lapSum / n
  return {
    sharpness: lapSquares / n - lapMean * lapMean,
    brightness: mean,
    contrast: Math.sqrt(squares / n),
  }
}

/** What the measures of a picture of the given width mean for reading it. */
export function judge(width: number, m: Measures): { unusable: string[]; warnings: string[] } {
  const unusable: string[] = []
  const warnings: string[] = []
  if (width < UNUSABLE_WIDTH) unusable.push(`it is only ${width} px wide`)
  else if (width < SMALL_WIDTH)
    warnings.push(`The image is only ${width} px wide, so small letters may be misread. A closer photo reads better.`)

  if (m.sharpness < UNUSABLE_SHARPNESS) unusable.push('it is too blurry to read')
  else if (m.sharpness < BLURRY) warnings.push('The image is blurry. Hold the camera steady and focus on the card.')

  if (m.brightness < UNUSABLE_DARK) unusable.push('it is too dark')
  else if (m.brightness < DARK) warnings.push('The image is dark. Use more light.')
  else if (m.brightness > UNUSABLE_BRIGHT) unusable.push('it is washed out by light')
  else if (m.brightness > BRIGHT) warnings.push('The image is very bright. Avoid glare and direct light.')

  if (m.contrast < UNUSABLE_CONTRAST) unusable.push('it has almost no contrast')
  else if (m.contrast < LOW_CONTRAST) warnings.push('The image has low contrast; text may be faint.')
  return { unusable, warnings }
}

/** Decodes the image (turned as its EXIF says) and checks it at MEASURE_WIDTH. */
export async function checkImage(file: File): Promise<ImageCheck> {
  const started = performance.now()
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' })
  try {
    const { width, height } = bitmap
    const w = MEASURE_WIDTH
    const h = Math.max(1, Math.round((height * MEASURE_WIDTH) / width))
    const canvas = new OffscreenCanvas(w, h)
    const context = canvas.getContext('2d', { willReadFrequently: true })
    if (!context) throw new Error('This browser cannot draw the image.')
    context.imageSmoothingEnabled = true
    context.imageSmoothingQuality = 'high'
    context.drawImage(bitmap, 0, 0, w, h)
    const measures = measure(context.getImageData(0, 0, w, h).data, w, h)
    return { width, height, ...measures, ...judge(width, measures), ms: Math.round(performance.now() - started) }
  } finally {
    bitmap.close()
  }
}
