import { useCallback, useEffect, useState } from 'react'

/** The app's pages, by path. Any other path shows the NID page. */
export type Route = 'nid' | 'documents'

const PATHS: Record<Route, string> = { nid: '/', documents: '/documents' }

const routeOf = (path: string): Route => (path.replace(/\/+$/, '') === PATHS.documents ? 'documents' : 'nid')

/**
 * The page the address bar shows, kept in step with the browser's back and forward buttons. The servers send
 * index.html for every path (Vite in development, nginx's try_files on a server), so /documents can be opened directly.
 */
export function useRoute() {
  const [route, setRoute] = useState<Route>(() => routeOf(window.location.pathname))

  useEffect(() => {
    const onPop = () => setRoute(routeOf(window.location.pathname))
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  const navigate = useCallback((next: Route) => {
    if (routeOf(window.location.pathname) !== next) window.history.pushState(null, '', PATHS[next])
    setRoute(next)
    window.scrollTo(0, 0)
  }, [])

  return { route, navigate, href: (r: Route) => PATHS[r] }
}
