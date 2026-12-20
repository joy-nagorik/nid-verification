import { useCallback } from 'react'

/** Shows a chosen file. */
export function Preview({ file, alt }: { file: File; alt: string }) {
  // The object URL lives exactly as long as the <img> shows this file.
  const attach = useCallback(
    (img: HTMLImageElement | null) => {
      if (!img) return
      const url = URL.createObjectURL(file)
      img.src = url
      return () => URL.revokeObjectURL(url)
    },
    [file],
  )
  return <img ref={attach} alt={alt} />
}
