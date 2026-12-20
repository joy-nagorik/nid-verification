export const seconds = (ms: number) => `${(ms / 1000).toFixed(2)} s`
export const dateTime = (time: number) =>
  new Date(time).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'medium' })
export const timeOnly = (time: number) =>
  new Date(time).toLocaleTimeString(undefined, { timeStyle: 'medium' })
export const megabytes = (mb: number) => `${Math.round(mb).toLocaleString()} MB`
export const percent = (fraction: number) => `${(fraction * 100).toFixed(1)}%`
