import type { FaceEngineHealth, SelectedModels } from '../api'
import { DETECTORS, LIVENESS_CHECKERS, MATCHERS } from '../engines'

/** One task's libraries, as the API's .env selects them. */
function Task({ legend, ids, names, health }: {
  legend: string
  ids: string[]
  names: { id: string; name: string }[]
  health: FaceEngineHealth[] | undefined
}) {
  return (
    <div className="engines">
      <span className="legend">{legend}</span>
      {ids.length === 0 ? (
        <span className="muted">none</span>
      ) : (
        <ul>
          {ids.map((id) => {
            const engine = health?.find((e) => e.id === id)
            return (
              <li key={id}>
                {names.find((n) => n.id === id)?.name ?? id}
                {engine && !engine.available && (
                  <span className="tag" title={engine.error ?? undefined}>
                    offline
                  </span>
                )}
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}

/** The face libraries the API runs on the uploaded pictures. They are set in the API's .env, not here. */
export function FacePicker({ models, health }: { models: SelectedModels | undefined; health: FaceEngineHealth[] | undefined }) {
  if (!models) return null
  return (
    <>
      <Task legend="Face detection" ids={models.detectors} names={DETECTORS} health={health} />
      <Task legend="Face matching" ids={models.matchers} names={MATCHERS} health={health} />
      <Task
        legend="Passive liveness"
        ids={models.passive ? [models.passive] : []}
        names={[{ id: 'minifasnet', name: 'MiniFASNet' }]}
        health={health}
      />
      <Task legend="Active liveness" ids={models.checkers} names={LIVENESS_CHECKERS} health={health} />
    </>
  )
}
