import fs from 'node:fs'
import path from 'node:path'
import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

const defaultApiBaseUrl = 'http://localhost:5198'

// The NID API's base URL, from VITE_API_BASE_URL in .env (see .env.example).
function apiBaseUrl(mode: string): string {
  const value = loadEnv(mode, import.meta.dirname, 'VITE_').VITE_API_BASE_URL?.trim() || defaultApiBaseUrl
  let url: URL
  try {
    url = new URL(value)
  } catch {
    throw new Error(`VITE_API_BASE_URL in frontend/.env is not a URL: "${value}"`)
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new Error(`VITE_API_BASE_URL in frontend/.env must start with http:// or https://: "${value}"`)
  }
  // Without a trailing slash or /api, since the calls already start with /api.
  return url.href.replace(/\/+$/, '').replace(/\/api$/, '')
}

// https://vite.dev/config/
export default defineConfig(({ command, mode }) => ({
  plugins: [react()],
  server: {
    host: true,
    port: 5180,
    strictPort: true, // fail loudly instead of silently moving to another port
    // Accept connections through an ngrok tunnel (scripts/ngrok.sh). Over HTTPS, Vite checks the host
    // only for its live-reload WebSocket, which would otherwise be refused for ngrok addresses.
    allowedHosts: ['.ngrok-free.app', '.ngrok-free.dev', '.ngrok.app', '.ngrok.dev', '.ngrok.io'],
    https: {
      key: fs.readFileSync(path.resolve(import.meta.dirname, '.cert/key.pem')),
      cert: fs.readFileSync(path.resolve(import.meta.dirname, '.cert/cert.pem')),
    },
    // Forward API calls to the ASP.NET backend at VITE_API_BASE_URL, so no CORS setup is needed. changeOrigin
    // sends the backend its own host name, which a backend behind nginx (a server name, HTTPS) needs. Only the dev
    // server forwards; a build ignores the setting (on a server, nginx forwards /api).
    proxy: command === 'serve' ? { '/api': { target: apiBaseUrl(mode), changeOrigin: true } } : undefined,
  },
}))
