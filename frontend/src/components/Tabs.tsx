import { useRef, type KeyboardEvent, type ReactNode } from 'react'

export type Tab = {
  id: string
  title: string
  /** Library or model behind this tab. */
  engine: string
  /** Extra detail shown at the top of the panel. */
  description: string
  content: ReactNode
}

type Props = {
  label: string
  tabs: Tab[]
  active: string
  onSelect: (id: string) => void
}

export function Tabs({ label, tabs, active, onSelect }: Props) {
  const buttons = useRef<(HTMLButtonElement | null)[]>([])

  function onKeyDown(event: KeyboardEvent, index: number) {
    const step = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0
    if (!step) return
    event.preventDefault()
    const next = (index + step + tabs.length) % tabs.length
    onSelect(tabs[next].id)
    buttons.current[next]?.focus()
  }

  return (
    <>
      <div className="tablist" role="tablist" aria-label={label}>
        {tabs.map((tab, i) => (
          <button
            key={tab.id}
            ref={(el) => {
              buttons.current[i] = el
            }}
            type="button"
            role="tab"
            id={`tab-${tab.id}`}
            aria-controls={`panel-${tab.id}`}
            aria-selected={tab.id === active}
            tabIndex={tab.id === active ? 0 : -1}
            onClick={() => onSelect(tab.id)}
            onKeyDown={(e) => onKeyDown(e, i)}
          >
            <strong>{tab.title}</strong>
            <small>{tab.engine}</small>
          </button>
        ))}
      </div>
      {/* Panels stay mounted so their state survives switching tabs. */}
      {tabs.map((tab) => (
        <div
          key={tab.id}
          role="tabpanel"
          id={`panel-${tab.id}`}
          aria-labelledby={`tab-${tab.id}`}
          hidden={tab.id !== active}
        >
          <p className="muted engine">{tab.description}</p>
          {tab.content}
        </div>
      ))}
    </>
  )
}
