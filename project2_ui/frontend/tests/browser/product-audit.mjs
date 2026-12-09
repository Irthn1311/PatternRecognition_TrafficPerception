import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { chromium } from 'playwright'

const origin = process.env.PRODUCT_AUDIT_ORIGIN ?? 'http://127.0.0.1:4443'
const output = process.argv[2]
if (!output) throw Error('Provide an output directory for the audit')
await mkdir(output, { recursive: true })
const browser = await chromium.launch({ channel: 'msedge' })
const records = []
const routes = { overview: 'Recognition Studio', classification: 'Classification Lab', image: 'Image Lab',
  video: 'Video Lab', simulation: 'Simulation Lab', research: 'Research & Models' }
try {
  for (const width of [1366, 1920, 1024]) {
    const context = await browser.newContext({ viewport: { width, height: width === 1920 ? 1080 : 768 },
      deviceScaleFactor: width === 1920 ? 2 : 1 })
    try {
      const page = await context.newPage()
      for (const [route, title] of Object.entries(routes)) {
        let errors = []
        const report = error => errors.push(error.message)
        page.on('pageerror', report)
        await page.goto(origin + '/#' + route)
        await page.getByRole('heading', { name: title, level: 1, exact: true }).waitFor()
        await page.evaluate(async () => { await document.fonts.ready })
        if (route === 'overview') await page.locator('.banner-media img').evaluate(image => image.decode(), undefined, { timeout: 10000 })
        if (route === 'research') await page.getByRole('heading', { name: 'Learning curves' }).waitFor()
        const size = await page.evaluate(() => ({ documentWidth: document.documentElement.scrollWidth,
          bodyHeight: document.documentElement.scrollHeight, title: document.querySelector('h1')?.textContent }))
        const file = width + '-' + route + '.png'
        await page.screenshot({ path: join(output, file), animations: 'disabled' })
        records.push({ width, route, file, ...size, errors })
        page.off('pageerror', report)
      }
    } finally { await context.close() }
  }
} finally { await browser.close() }
await writeFile(join(output, 'audit.json'), JSON.stringify(records, null, 2) + '\n')
