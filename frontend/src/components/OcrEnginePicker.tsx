import { OCR_ENGINES } from '../engines'
import type { OcrEngineChoice } from '../useOcrEngines'

const nameOf = (id: string) => OCR_ENGINES.find((e) => e.id === id)?.name ?? id

/** Checkboxes for the OCR engines the API offers. The ticked ones read the next card or document, one after another. */
export function OcrEnginePicker({ choice }: { choice: OcrEngineChoice }) {
  if (choice.offered.length === 0) {
    return <p className="muted engine-picker">OCR engines: waiting for the API…</p>
  }
  return (
    <fieldset className="engine-picker">
      <legend>OCR engines</legend>
      <div className="engine-options">
        {choice.offered.map((e) => (
          <label key={e.id} title={e.skipReason ?? e.model ?? undefined}>
            <input type="checkbox" checked={choice.selected.includes(e.id)} onChange={() => choice.toggle(e.id)} />
            {nameOf(e.id)}
            {!e.runnable && <span className="tag">{e.available ? 'skipped: not on this CPU' : 'offline'}</span>}
          </label>
        ))}
      </div>
      <p className="muted">
        {choice.selected.length === 0
          ? 'Tick at least one engine.'
          : 'Run one after another; the best reading of each field is picked.'}{' '}
        {!choice.isDefault && (
          <button type="button" className="link" onClick={choice.reset}>
            Back to the default ({choice.defaults.map(nameOf).join(', ') || 'none'})
          </button>
        )}
      </p>
    </fieldset>
  )
}
