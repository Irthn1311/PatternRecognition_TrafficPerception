import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests/browser',
  timeout: 60_000,
  expect: { timeout: 15_000 },
  workers: 1,
  reporter: [['line'], ['json', { outputFile: '../../runs/m3i/browser_raw.json' }]],
  outputDir: '../../runs/m3i/playwright',
  use: {
    baseURL: process.env.M3_BROWSER_ORIGIN ?? 'http://127.0.0.1:5173',
    channel: 'msedge',
    viewport: { width: 1366, height: 768 },
    trace: 'retain-on-failure',
  },
})
