import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const target = process.env.TRAFFIC_API_ORIGIN ?? 'http://127.0.0.1:8000'
const proxy = Object.fromEntries(
  ['/health', '/models', '/predict', '/analyze', '/demo', '/docs', '/openapi.json', '/redoc']
    .map(path => [path, { target, changeOrigin: true }]),
)
proxy['/sim-live'] = { target: process.env.TRAFFIC_SIM_ORIGIN ?? 'http://127.0.0.1:8091', changeOrigin: true }
export default defineConfig({
  plugins: [react()],
  server: { host: '127.0.0.1', strictPort: true, proxy },
  preview: { host: '127.0.0.1', strictPort: true, proxy },
})
