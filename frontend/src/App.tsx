import { useRef, useState } from 'react'
import type { Expected } from './accuracy'
import { DocumentsPage } from './components/DocumentsPage'
import { FacePicker } from './components/FacePicker'
import { FaceResults } from './components/FaceResults'
import { ImageCheckNote } from './components/ImageCheckNote'
import { ImageInput } from './components/ImageInput'
import { LiveCheck } from './components/LiveCheck'
import { NidResult } from './components/NidResult'
import { OcrEnginePicker } from './components/OcrEnginePicker'
import { Summary } from './components/Summary'
import { Tabs } from './components/Tabs'
import { FACE_ENGINES, LIVENESS_CHECKERS, OCR_ENGINES, type OcrColumn } from './engines'
import { useDocument } from './useDocument'
import { useFaceChecks } from './useFaceChecks'
import { healthProblems, useHealth } from './useHealth'
import { useImageCheck } from './useImageCheck'
import { useOcr } from './useOcr'
import { useOcrEngines } from './useOcrEngines'
import { useRoute, type Route } from './useRoute'

export default function App() {
  const [nid, setNid] = useState<File | null>(null)
  const [nidBack, setNidBack] = useState<File | null>(null)
  const [selfie, setSelfie] = useState<File | null>(null)
  const [tab, setTab] = useState('summary')
  const [expected, setExpected] = useState<Expected>({})
  const [extracting, setExtracting] = useState(false)
  // Changes whenever a running extraction becomes obsolete.
  const generation = useRef(0)
  const { health, error: healthError } = useHealth()
  // The face libraries the API's .env selects; the page only shows them.
  const models = health?.selected
  // The OCR engines are chosen here, from those the API offers, for the NID and the other documents alike.
  const ocrEngines = useOcrEngines(health)
  const problems = healthError ? [healthError] : healthProblems(health, ocrEngines.selected)
  // The API runs the engines, skips those that cannot run on its CPU and picks the best readings.
  const ocr = useOcr()
  const faces = useFaceChecks(nid, selfie, models)
  const [liveCheck, setLiveCheck] = useState(false)
  const frontCheck = useImageCheck(nid)
  const backCheck = useImageCheck(nidBack)
  const frontUnusable = (frontCheck?.unusable.length ?? 0) > 0
  const { route, navigate, href } = useRoute()
  // The other KYC documents, on their own page. Kept here, so their pages and results survive switching pages.
  const etin = useDocument('etin')
  const bank = useDocument('bank')
  const income = useDocument('income')
  const documents = [etin, bank, income]

  /** For a new card: its results and the correct values entered for the old one go. */
  function resetExtraction() {
    stopExtraction()
    setExpected({})
  }

  function stopExtraction() {
    generation.current++
    setExtracting(false)
    ocr.reset()
  }

  function changeNid(file: File | null) {
    setNid(file)
    resetExtraction()
    faces.resetPictures()
  }

  // The face checks use the front only, so their results stay.
  function changeNidBack(file: File | null) {
    setNidBack(file)
    resetExtraction()
  }

  function changeSelfie(file: File | null) {
    setSelfie(file)
    faces.resetPictures()
    // With both pictures there, the checks start at once. The button is still there to run them again.
    if (file && nid) {
      setTab('summary')
      void faces.runPictures({ nid, selfie: file })
    }
  }

  // The correct values entered so far go with the request: the API picks the best readings with them.
  async function extract(front: File) {
    stopExtraction()
    const run = generation.current
    setExtracting(true)
    setTab('summary')
    // With your picture there, the face checks run too: first, as they take about a second, and not at the
    // same time as OCR, so that neither slows the other and the timings stay comparable.
    if (selfie && !faces.running) await faces.runPictures({ nid: front, selfie })
    if (generation.current !== run) return
    // The API reads with one engine after the other, for the same reason.
    await ocr.start(front, nidBack, ocrEngines.selected, expected)
    if (generation.current === run) setExtracting(false)
  }

  // The NID's names as the API chose them, so it can check the name on a document against them.
  const nidNames = Object.fromEntries(
    ocr.fields.filter((f) => (f.key === 'nameEn' || f.key === 'nameBn') && f.value).map((f) => [f.key, f.value ?? '']),
  )

  const pageLink = (to: Route, text: string) => (
    <a
      href={href(to)}
      aria-current={route === to ? 'page' : undefined}
      onClick={(e) => {
        e.preventDefault()
        navigate(to)
      }}
    >
      {text}
    </a>
  )

  // The engines of the last reading, in the API's order; before one, those chosen.
  const columns: OcrColumn[] = (ocr.ids.length > 0 ? ocr.ids : ocrEngines.selected).map((id) => {
    const name = OCR_ENGINES.find((e) => e.id === id)?.name ?? id
    const engine = health?.ocr.find((e) => e.id === id)
    const { data, busy, error, skipped } = ocr.runOf(id)
    const version = data?.engine.version ?? engine?.version
    return { id, name, label: version ? `${name} ${version}` : name, health: engine, data, busy, error, skipped }
  })

  const unavailable = 'Engine details are unavailable until the service responds.'

  return (
    <main>
      <header>
        <h1>NID Verify</h1>
        <p>R&amp;D prototype: OCR engine and face library comparison</p>
        <nav className="pages" aria-label="Pages">
          {pageLink('nid', 'NID and face')}
          {pageLink('documents', 'Other documents')}
        </nav>
      </header>

      {problems.map((p) => (
        <p key={p} className="alert error">
          {p}
        </p>
      ))}

      {route === 'documents' ? (
        <DocumentsPage
          documents={documents}
          nidNames={nidNames}
          ocrEngines={ocrEngines}
          nidHref={href('nid')}
          onOpenNid={() => navigate('nid')}
        />
      ) : (
        <div className="layout">
          <div className="uploads">
            <section>
              <h2>NID card</h2>
              <h4>Front (required)</h4>
              <ImageInput
                label="Upload NID front"
                hint="Image or PDF. Choose two files for front and back, or one with both sides."
                facing="environment"
                file={nid}
                onChange={changeNid}
                pdf
                onSecondPage={setNidBack}
              />
              {nid && <ImageCheckNote check={frontCheck} side="front" />}
              <h4 className="next-side">Back (optional)</h4>
              <ImageInput
                label="Upload NID back"
                hint="Image or PDF. Keep it upright."
                facing="environment"
                file={nidBack}
                onChange={changeNidBack}
                pdf
              />
              {nidBack && <ImageCheckNote check={backCheck} side="back" />}
              {nidBack && !nid && <p className="muted">Add the front image to extract data.</p>}
              <div className="row">
                <span className="action">
                  <button
                    type="button"
                    disabled={!nid || frontUnusable || extracting || ocrEngines.selected.length === 0}
                    onClick={() => nid && void extract(nid)}
                  >
                    {extracting ? 'Reading card…' : 'Extract data'}
                  </button>
                </span>
              </div>
              <OcrEnginePicker choice={ocrEngines} />
              {ocr.error && <p className="alert error">{ocr.error}</p>}
              {columns.map((c) =>
                c.error ? (
                  <p key={c.id} className="alert error">
                    {c.name}: {c.error}
                  </p>
                ) : (
                  c.skipped && (
                    <p key={c.id} className="alert warn">
                      {c.name} skipped: {c.skipped}
                    </p>
                  )
                ),
              )}
            </section>

            <section>
              <h2>Your picture</h2>
              <ImageInput
                label="Upload your picture"
                hint="One face, facing the camera, good light."
                facing="user"
                file={selfie}
                onChange={changeSelfie}
                action={
                  <button
                    type="button"
                    disabled={!faces.canRun || faces.running}
                    onClick={() => {
                      setTab('summary')
                      void faces.runPictures()
                    }}
                  >
                    {faces.running ? 'Checking…' : 'Run face checks'}
                  </button>
                }
              />
              {selfie && !nid && <p className="muted">Add the NID image to compare faces.</p>}
              <FacePicker models={models} health={health?.face} />
              {faces.errors.map((e) => (
                <p key={e} className="alert error">
                  {e}
                </p>
              ))}
            </section>

            <section>
              <h2>Active liveness</h2>
              {liveCheck ? (
                <LiveCheck
                  onClose={() => setLiveCheck(false)}
                  onDone={(frames) => {
                    setLiveCheck(false)
                    setTab('summary')
                    void faces.runActive(frames)
                  }}
                />
              ) : (
                <>
                  <p className="muted">
                    {(models?.checkers ?? [])
                      .map((id) => LIVENESS_CHECKERS.find((c) => c.id === id)?.name ?? id)
                      .join(', ') || 'The API'}{' '}
                    checks that you blink and turn your head when asked.
                  </p>
                  <div className="row">
                    <button
                      type="button"
                      disabled={faces.activeBusy}
                      onClick={() => setLiveCheck(true)}
                    >
                      {faces.activeBusy ? 'Checking…' : 'Start live check'}
                    </button>
                  </div>
                </>
              )}
            </section>
          </div>

          <section className="details" aria-label="Details">
            <h2>Details</h2>
            <Tabs
              label="Result details"
              active={tab}
              onSelect={setTab}
              tabs={[
                {
                  id: 'summary',
                  title: 'Summary',
                  engine: 'All results',
                  description: 'Face results and NID data together. Open a tab for one engine or library.',
                  content: (
                    <Summary
                      columns={columns}
                      ocr={ocr}
                      extracting={extracting}
                      faces={faces}
                      nid={nid}
                      selfie={selfie}
                      expected={expected}
                      onExpected={(key, value) => setExpected((current) => ({ ...current, [key]: value }))}
                      onClearExpected={() => setExpected({})}
                      onOpen={setTab}
                    />
                  ),
                },
                ...columns.map((c) => ({
                  id: c.id,
                  title: c.name,
                  engine: c.label,
                  description: c.health?.model
                    ? `${c.health.model}. Languages: ${c.health.languages.join(', ')}. Photo and signature come from the face service.`
                    : unavailable,
                  content: c.data ? (
                    <NidResult result={c.data} />
                  ) : (
                    <p className="muted">
                      {c.skipped
                        ? `Skipped: ${c.skipped}`
                        : c.busy
                          ? 'Reading card…'
                          : 'Click “Extract data” to see its results.'}
                    </p>
                  ),
                })),
                ...FACE_ENGINES.filter(({ id }) => health?.face.some((e) => e.id === id)).map(({ id, name }) => {
                  const engine = health?.face.find((e) => e.id === id)
                  return {
                    id: `face-${id}`,
                    title: name,
                    engine: engine?.version ? `${name} ${engine.version}` : name,
                    description: engine?.model ? `${engine.model}. Runtime: ${engine.runtime}.` : unavailable,
                    content: <FaceResults checks={faces} nid={nid} selfie={selfie} only={id} />,
                  }
                }),
              ]}
            />
          </section>
        </div>
      )}
    </main>
  )
}
