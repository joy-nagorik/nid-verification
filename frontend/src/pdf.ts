/** Longest side of a rendered page. The API works at up to 4000 px; a card on an A4 page stays sharp. */
const PAGE_SIZE = 3600

export const isPdf = (file: File) => file.type === 'application/pdf' || /\.pdf$/i.test(file.name)

/**
 * Renders the first pages of a PDF as PNG files, in the browser, so every check that takes an image also
 * takes a PDF. Page 1 is the front (or both sides), page 2 the back.
 */
export async function pdfToImages(file: File, maxPages = 2): Promise<File[]> {
  // Loaded on first use: it is large and most uploads are images.
  const pdfjs = await import('pdfjs-dist')
  pdfjs.GlobalWorkerOptions.workerSrc = new URL('pdfjs-dist/build/pdf.worker.min.mjs', import.meta.url).href

  const task = pdfjs.getDocument({ data: new Uint8Array(await file.arrayBuffer()) })
  try {
    const pdf = await task.promise
    const name = file.name.replace(/\.pdf$/i, '')
    const pages: File[] = []
    for (let n = 1; n <= Math.min(pdf.numPages, maxPages); n++) {
      const page = await pdf.getPage(n)
      const base = page.getViewport({ scale: 1 })
      const viewport = page.getViewport({ scale: PAGE_SIZE / Math.max(base.width, base.height) })
      const canvas = document.createElement('canvas')
      canvas.width = Math.round(viewport.width)
      canvas.height = Math.round(viewport.height)
      await page.render({ canvas, viewport }).promise
      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'))
      if (!blob) throw new Error(`Page ${n} of the PDF could not be drawn.`)
      pages.push(new File([blob], `${name}-page-${n}.png`, { type: 'image/png' }))
    }
    return pages
  } finally {
    await task.destroy()
  }
}
