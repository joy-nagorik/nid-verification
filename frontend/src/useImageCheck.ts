import { useEffect, useState } from 'react'
import { checkImage, type ImageCheck } from './imageCheck'

/** The quick usability check of a chosen image (imageCheck.ts); null while it runs, or with no image. */
export function useImageCheck(file: File | null): ImageCheck | null {
  const [check, setCheck] = useState<{ file: File; result: ImageCheck } | null>(null)

  useEffect(() => {
    if (!file) return
    let current = true
    checkImage(file).then(
      (result) => current && setCheck({ file, result }),
      // An image the browser cannot decode is left to the server, which says what is wrong with it.
      () => current && setCheck(null),
    )
    return () => {
      current = false
    }
  }, [file])

  return check && check.file === file ? check.result : null
}
