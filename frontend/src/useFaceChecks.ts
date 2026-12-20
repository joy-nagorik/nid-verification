import { useRef, useState } from 'react'
import {
  runFaceChecks,
  runLiveCheck,
  type CameraFrame,
  type FaceResponse,
  type LivenessResponse,
  type ModelRun,
  type SelectedModels,
} from './api'
import { DETECTORS, LIVENESS_CHECKERS, MATCHERS } from './engines'

/** What the user knows to be true, to judge the results against. Null if not said. */
export type Truth = { samePerson: boolean | null; selfieLive: boolean | null; cameraLive: boolean | null }

const UNKNOWN: Truth = { samePerson: null, selfieLive: null, cameraLive: null }

/** One library's state, as the screen shows it. */
export type Slot<T> = { data: T | null; busy: boolean; error: string | null }

function slot<T>(run: ModelRun<string, T> | null | undefined, busy: boolean): Slot<T> {
  return { data: run?.result ?? null, busy, error: run?.status === 'error' ? run.message : null }
}

/**
 * What the API answered for the face libraries its .env selects (`models`, from its health check). The pictures
 * are checked in one call and the live camera check in another; each answers once all its libraries are done,
 * with the best of them and the verification checks.
 */
export function useFaceChecks(nid: File | null, selfie: File | null, models: SelectedModels | undefined) {
  const selected = {
    detect: new Set<string>(models?.detectors ?? []),
    match: new Set<string>(models?.matchers ?? []),
    passive: models?.passive != null,
    active: new Set<string>(models?.checkers ?? []),
  }
  const [truth, setTruth] = useState<Truth>(UNKNOWN)
  const [pictures, setPictures] = useState<FaceResponse | null>(null)
  const [picturesError, setPicturesError] = useState<string | null>(null)
  const [running, setRunning] = useState(false)
  const [live, setLive] = useState<LivenessResponse | null>(null)
  const [liveError, setLiveError] = useState<string | null>(null)
  const [activeBusy, setActiveBusy] = useState(false)
  const picturesCall = useRef<AbortController | null>(null)
  const liveCall = useRef<AbortController | null>(null)

  const canRun =
    ((nid !== null || selfie !== null) && selected.detect.size > 0) ||
    (nid !== null && selfie !== null && selected.match.size > 0) ||
    (selfie !== null && selected.passive)

  function clearResults() {
    picturesCall.current?.abort()
    picturesCall.current = null
    setPictures(null)
    setPicturesError(null)
    setRunning(false)
  }

  /** For new pictures. The live camera check does not use them, so it is kept. */
  function resetPictures() {
    clearResults()
    setTruth((t) => ({ ...t, samePerson: null, selfieLive: null }))
  }

  /** Pass the pictures when they were chosen in the same event, before this hook has seen them. */
  async function runPictures(given: { nid: File | null; selfie: File | null } = { nid, selfie }) {
    clearResults()
    const controller = new AbortController()
    picturesCall.current = controller
    setRunning(true)
    try {
      const answer = await runFaceChecks(
        { idImage: given.nid, selfie: given.selfie, samePerson: truth.samePerson },
        controller.signal,
      )
      if (!controller.signal.aborted) setPictures(answer)
    } catch (e) {
      if (!controller.signal.aborted) setPicturesError(e instanceof Error ? e.message : String(e))
    } finally {
      if (!controller.signal.aborted) setRunning(false)
    }
  }

  async function runActive(frames: CameraFrame[]) {
    liveCall.current?.abort()
    const controller = new AbortController()
    liveCall.current = controller
    setTruth((t) => ({ ...t, cameraLive: null }))
    setLive(null)
    setLiveError(null)
    setActiveBusy(true)
    try {
      const answer = await runLiveCheck(frames, null, controller.signal)
      if (!controller.signal.aborted) setLive(answer)
    } catch (e) {
      if (!controller.signal.aborted) setLiveError(e instanceof Error ? e.message : String(e))
    } finally {
      if (!controller.signal.aborted) setActiveBusy(false)
    }
  }

  // Shown per library, as the screen lists them. While a call runs, each library it covers is busy.
  const detect = Object.fromEntries(
    DETECTORS.map(({ id }) => [id, slot(pictures?.detection.find((r) => r.id === id), running && selected.detect.has(id))]),
  ) as Record<(typeof DETECTORS)[number]['id'], Slot<NonNullable<FaceResponse['detection'][number]['result']>>>
  const match = Object.fromEntries(
    MATCHERS.map(({ id }) => [id, slot(pictures?.matching.find((r) => r.id === id), running && selected.match.has(id))]),
  ) as Record<(typeof MATCHERS)[number]['id'], Slot<NonNullable<FaceResponse['matching'][number]['result']>>>
  const passive = slot(pictures?.passive, running && selected.passive)
  const active = Object.fromEntries(
    LIVENESS_CHECKERS.map(({ id }) => [id, slot(live?.checkers.find((r) => r.id === id), activeBusy && selected.active.has(id))]),
  ) as Record<(typeof LIVENESS_CHECKERS)[number]['id'], Slot<NonNullable<LivenessResponse['checkers'][number]['result']>>>

  return {
    detect,
    match,
    passive,
    active,
    /** The API's picks of the best library for each task. */
    best: { detector: pictures?.bestDetector ?? null, matcher: pictures?.bestMatcher ?? null, active: live?.best ?? null },
    /** The API's verification checks; null until the call that makes each has answered. */
    verification: {
      faceMatch: pictures?.faceMatch ?? null,
      realPicture: pictures?.realPicture ?? null,
      livePerson: live?.livePerson ?? null,
    },
    /** A whole call failed, rather than one library. */
    errors: [picturesError, liveError].filter((e): e is string => e !== null),
    /** The libraries the API runs, by task. */
    selected,
    truth,
    setTruth,
    running,
    canRun,
    runPictures,
    resetPictures,
    activeBusy,
    runActive,
  }
}

export type FaceChecks = ReturnType<typeof useFaceChecks>
