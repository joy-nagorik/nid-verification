import { useState } from 'react'
import { MAX_PAGES } from '../documents'
import { isPdf, pdfToImages } from '../pdf'
import { CameraCapture } from './CameraCapture'
import { Preview } from './Preview'

type Props = {
  label: string
  hint: string
  pages: File[]
  onChange: (pages: File[]) => void
}

const ACCEPT = 'image/jpeg,image/png,image/webp,image/bmp,image/tiff,application/pdf'

/**
 * The pages of one document: images, PDFs (each page becomes an image) or camera photos, in order, up to
 * MAX_PAGES. New files are added after the pages already there.
 */
export function DocumentInput({ label, hint, pages, onChange }: Props) {
  const [camera, setCamera] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [converting, setConverting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  function add(found: File[]) {
    const all = [...pages, ...found]
    setError(all.length > MAX_PAGES ? `Only the first ${MAX_PAGES} pages are kept.` : null)
    onChange(all.slice(0, MAX_PAGES))
  }

  async function pick(files: FileList | null) {
    const picked = [...(files ?? [])]
    if (picked.length === 0) return
    if (picked.some((f) => !f.type.startsWith('image/') && !isPdf(f))) {
      setError('Choose images or PDFs.')
      return
    }
    setConverting(picked.some(isPdf))
    try {
      const found: File[] = []
      for (const file of picked) {
        if (!isPdf(file)) found.push(file)
        else {
          const rendered = await pdfToImages(file, MAX_PAGES)
          if (rendered.length === 0) throw new Error('The PDF has no pages.')
          found.push(...rendered)
        }
      }
      add(found)
    } catch (e) {
      setError(`The PDF could not be read. ${e instanceof Error ? e.message : ''}`.trim())
    } finally {
      setConverting(false)
    }
  }

  if (camera) {
    return (
      <CameraCapture
        facing="environment"
        onClose={() => setCamera(false)}
        onCapture={(photo) => {
          setCamera(false)
          add([photo])
        }}
      />
    )
  }

  const full = pages.length >= MAX_PAGES
  return (
    <div>
      <label
        className={dragging ? 'dropzone small-zone dragging' : 'dropzone small-zone'}
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          if (!full) void pick(e.dataTransfer.files)
        }}
      >
        <input
          type="file"
          accept={ACCEPT}
          aria-label={label}
          multiple
          disabled={converting || full}
          onChange={(e) => {
            void pick(e.target.files)
            e.target.value = '' // allow choosing the same file again
          }}
        />
        <span>
          <strong>{converting ? 'Reading PDF…' : full ? `${MAX_PAGES} pages added` : label}</strong>
          <small>{hint}</small>
        </span>
      </label>
      {pages.length > 0 && (
        <ol className="page-thumbs" aria-label={`${label}: pages`}>
          {pages.map((page, i) => (
            <li key={`${page.name}-${i}`}>
              <Preview file={page} alt={`Page ${i + 1}`} />
              <button
                type="button"
                className="secondary small"
                aria-label={`Remove page ${i + 1}`}
                onClick={() => onChange(pages.filter((_, j) => j !== i))}
              >
                ×
              </button>
              <small>{i + 1}</small>
            </li>
          ))}
        </ol>
      )}
      {error && <p className="alert warn">{error}</p>}
      <div className="row">
        <button type="button" className="secondary" disabled={full} onClick={() => setCamera(true)}>
          Use camera
        </button>
        {pages.length > 0 && (
          <button type="button" className="secondary" onClick={() => onChange([])}>
            Remove all
          </button>
        )}
      </div>
    </div>
  )
}
