import { useState, type ReactNode } from 'react'
import { isPdf, pdfToImages } from '../pdf'
import { CameraCapture } from './CameraCapture'
import { Preview } from './Preview'

type Props = {
  label: string
  hint: string
  facing: 'user' | 'environment'
  file: File | null
  onChange: (file: File | null) => void
  /** Accept PDFs; their first page becomes the image. */
  pdf?: boolean
  /**
   * Set to take a second image: a second chosen file or the PDF's second page. Enables choosing two files.
   */
  onSecondPage?: (page: File) => void
  /** Primary button shown at the end of the toolbar. */
  action?: ReactNode
}

const IMAGE_TYPES = 'image/jpeg,image/png,image/webp,image/bmp,image/tiff'

export function ImageInput({ label, hint, facing, file, onChange, pdf, onSecondPage, action }: Props) {
  const [camera, setCamera] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [converting, setConverting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function pick(files: FileList | null) {
    const picked = [...(files ?? [])].slice(0, onSecondPage ? 2 : 1)
    if (picked.length === 0) return
    setError(null)
    if (picked.some((f) => !f.type.startsWith('image/') && !(pdf && isPdf(f)))) {
      setError(pdf ? 'Choose images or PDFs.' : 'Choose an image.')
      return
    }

    setConverting(picked.some(isPdf))
    try {
      // Each PDF gives its pages in order; the first two images found are the front and back.
      const images: File[] = []
      for (const file of picked) {
        if (!isPdf(file)) images.push(file)
        else {
          const pages = await pdfToImages(file)
          if (pages.length === 0) throw new Error('The PDF has no pages.')
          images.push(...pages)
        }
      }
      setCamera(false)
      onChange(images[0])
      if (images[1]) onSecondPage?.(images[1])
    } catch (e) {
      setError(`The PDF could not be read. ${e instanceof Error ? e.message : ''}`.trim())
    } finally {
      setConverting(false)
    }
  }

  if (camera) {
    return (
      <CameraCapture
        facing={facing}
        onClose={() => setCamera(false)}
        onCapture={(photo) => {
          setCamera(false)
          onChange(photo)
        }}
      />
    )
  }

  return (
    <div>
      <label
        className={dragging ? 'dropzone dragging' : 'dropzone'}
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          void pick(e.dataTransfer.files)
        }}
      >
        <input
          type="file"
          accept={pdf ? `${IMAGE_TYPES},application/pdf` : IMAGE_TYPES}
          aria-label={label}
          multiple={!!onSecondPage}
          disabled={converting}
          onChange={(e) => {
            void pick(e.target.files)
            e.target.value = '' // allow choosing the same file again
          }}
        />
        {converting ? (
          <span>
            <strong>Reading PDF…</strong>
          </span>
        ) : file ? (
          <Preview file={file} alt={`${label} preview`} />
        ) : (
          <span>
            <strong>{label}</strong>
            <small>{hint}</small>
          </span>
        )}
      </label>
      {error && <p className="alert error">{error}</p>}
      <div className="row">
        <button type="button" className="secondary" onClick={() => setCamera(true)}>
          Use camera
        </button>
        {file && (
          <button type="button" className="secondary" onClick={() => onChange(null)}>
            Remove
          </button>
        )}
        {action && <span className="action">{action}</span>}
      </div>
    </div>
  )
}
