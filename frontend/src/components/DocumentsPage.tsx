import { useState } from 'react'
import { DOCUMENTS } from '../documents'
import type { DocumentState } from '../useDocument'
import type { OcrEngineChoice } from '../useOcrEngines'
import { DocumentInput } from './DocumentInput'
import { DocumentResult } from './DocumentResult'
import { OcrEnginePicker } from './OcrEnginePicker'
import { Tabs } from './Tabs'

type Props = {
  documents: DocumentState[]
  /** The NID's names from the NID page (nameEn, nameBn); empty until the NID is read. */
  nidNames: Record<string, string>
  /** The OCR engines chosen, shared with the NID page. */
  ocrEngines: OcrEngineChoice
  /** Link to the NID page. */
  nidHref: string
  onOpenNid: () => void
}

/**
 * The other KYC documents, on their own page: the e-TIN certificate, a bank cheque or statement, and a source of fund
 * or income document. Each is uploaded and read on its own, with the OCR engines ticked here; the name on each is
 * checked against the NID's, once the NID page has read it.
 */
export function DocumentsPage({ documents, nidNames, ocrEngines, nidHref, onOpenNid }: Props) {
  const [tab, setTab] = useState(`doc-${documents[0]?.type ?? 'etin'}`)
  const names = [nidNames.nameEn, nidNames.nameBn].filter(Boolean)

  function read(document: DocumentState) {
    setTab(`doc-${document.type}`)
    void document.start(ocrEngines.selected, names.length > 0 ? nidNames : null)
  }

  return (
    <div className="layout">
      <div className="uploads">
        <section>
          <h2>NID names</h2>
          {names.length > 0 ? (
            <p className="muted">
              Each document’s name is checked against <strong>{names.join(' · ')}</strong>, from the{' '}
              <a
                href={nidHref}
                onClick={(e) => {
                  e.preventDefault()
                  onOpenNid()
                }}
              >
                NID page
              </a>
              .
            </p>
          ) : (
            <p className="muted">
              To check each document’s name against the NID, first extract the NID data on the{' '}
              <a
                href={nidHref}
                onClick={(e) => {
                  e.preventDefault()
                  onOpenNid()
                }}
              >
                NID page
              </a>
              . The documents can be read without it.
            </p>
          )}
          <OcrEnginePicker choice={ocrEngines} />
        </section>

        {documents.map((d) => {
          const info = DOCUMENTS.find((x) => x.id === d.type)
          return (
            <section key={d.type}>
              <h2>{info?.title}</h2>
              <DocumentInput
                label={`Upload ${info?.title ?? 'document'}`}
                hint={info?.hint ?? 'Images or PDF.'}
                pages={d.pages}
                onChange={d.setPages}
              />
              <div className="row">
                <span className="action">
                  <button
                    type="button"
                    disabled={d.pages.length === 0 || d.running || ocrEngines.selected.length === 0}
                    onClick={() => read(d)}
                  >
                    {d.running ? 'Reading…' : `Read ${info?.short ?? 'document'}`}
                  </button>
                </span>
              </div>
              {d.error && <p className="alert error">{d.error}</p>}
            </section>
          )
        })}
      </div>

      <section className="details" aria-label="Document details">
        <h2>Details</h2>
        <Tabs
          label="Document results"
          active={tab}
          onSelect={setTab}
          tabs={documents.map((d) => {
            const info = DOCUMENTS.find((x) => x.id === d.type)
            return {
              id: `doc-${d.type}`,
              title: info?.short ?? d.type,
              engine: info?.title ?? d.type,
              description: `Reads ${info?.reads}. The name is compared with the NID’s.`,
              content: d.response ? (
                <DocumentResult response={d.response} />
              ) : (
                <p className="muted">
                  {d.running
                    ? 'Reading the document…'
                    : d.pages.length > 0
                      ? `Click “Read ${info?.short}” to see its results.`
                      : `Upload the ${info?.title ?? 'document'} on the left.`}
                </p>
              ),
            }
          })}
        />
      </section>
    </div>
  )
}
