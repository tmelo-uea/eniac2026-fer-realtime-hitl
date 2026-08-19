import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

const certPath = resolve(__dirname, 'certs', 'dev-cert.pem')
const keyPath = resolve(__dirname, 'certs', 'dev-key.pem')
const pfxPath = resolve(__dirname, 'certs', 'dev-cert.pfx')
const hasHttpsCert = existsSync(certPath) && existsSync(keyPath)
const hasHttpsPfx = existsSync(pfxPath)

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    https: hasHttpsPfx
      ? {
          pfx: readFileSync(pfxPath),
          passphrase: 'tcc2-dev',
        }
      : hasHttpsCert
      ? {
          cert: readFileSync(certPath),
          key: readFileSync(keyPath),
        }
      : undefined,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        secure: false,
        ws: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
})
