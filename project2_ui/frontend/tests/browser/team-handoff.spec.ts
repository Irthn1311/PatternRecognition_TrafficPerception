import { createHash } from 'node:crypto'
import { mkdirSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test } from '@playwright/test'

const mode = process.env.TRAFFIC_TEAM_BROWSER
const root = resolve('../../runs/m4handoff')

test('release CPU samples, video, exact replay and research', async ({ page, request }) => {
  test.skip(mode !== 'cpu', 'Extracted team release and CPU API required')
  test.setTimeout(180_000)
  const registry = await (await request.get('/models')).json()
  expect(registry.full_frame.device).toBe('cpu')
  const posted: string[] = []
  page.on('request', req => { if (req.method() === 'POST') posted.push(new URL(req.url()).pathname) })
  await page.goto('/#classification')
  await page.getByRole('button', { name: /Biển STOP/ }).first().click()
  const sign = page.waitForResponse(reply => reply.url().includes('/predict/sign'), { timeout: 60_000 })
  await page.getByRole('button', { name: 'Phân loại', exact: true }).click()
  expect((await sign).ok()).toBe(true)
  await page.getByRole('button', { name: 'Đèn giao thông', exact: true }).first().click()
  await page.getByRole('button', { name: /Đèn tín hiệu/ }).first().click()
  const light = page.waitForResponse(reply => reply.url().includes('/predict/light'), { timeout: 60_000 })
  await page.getByRole('button', { name: 'Phân loại', exact: true }).click()
  expect((await light).ok()).toBe(true)

  await page.goto('/#image')
  await page.getByRole('button', { name: /Giao thông hỗn hợp/ }).first().click()
  await page.getByRole('button', { name: 'Phân tích ảnh', exact: true }).click()
  await expect(page.getByLabel('Danh sách đối tượng')).toBeVisible({ timeout: 60_000 })
  await page.goto('/#video')
  await expect(page.getByRole('heading', { name: 'Video Lab' })).toBeVisible()
  await page.getByLabel('Chọn video').setInputFiles(resolve('../../team_samples/recorded-rgb.mp4'))
  await expect(page.getByRole('button', { name: 'Phân tích đoạn' })).toBeEnabled()

  await page.goto('/#simulation')
  await page.getByRole('button', { name: 'Mẫu MetaDrive', exact: true }).click()
  await page.getByLabel('Kết thúc (giây)').fill('0.25')
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await expect(page.getByRole('button', { name: 'JSONL', exact: true })).toBeEnabled({ timeout: 60_000 })
  await expect(page.getByRole('button', { name: 'Phân tích đoạn' })).toBeEnabled({ timeout: 60_000 })
  const beforeReplay = posted.filter(path => path === '/analyze/frame').length
  expect(beforeReplay).toBeGreaterThan(0)
  await page.getByRole('button', { name: 'Frame đã xử lý', exact: true }).click()
  await expect(page.getByLabel('Timeline frame đã xử lý')).toBeVisible()
  expect(posted.filter(path => path === '/analyze/frame').length).toBe(beforeReplay)
  await page.goto('/#research')
  await expect(page.getByRole('heading', { name: 'Research & Models' })).toBeVisible()
  expect((await (await request.get('/demo/research')).json()).final_receipts_status).toBe('verified')
  mkdirSync(root, { recursive: true })
  writeFileSync(resolve(root, 'fresh_browser.json'), JSON.stringify({ status: 'PASS', device: 'cpu', posted }, null, 2))
})

test('bounded browser clock correlation for an actual live JPEG', async ({ page, request }) => {
  test.skip(mode !== 'cuda', 'Extracted team release and CUDA bridge required')
  test.setTimeout(100_000)
  await page.goto('/#simulation')
  await page.getByRole('button', { name: 'MetaDrive trực tiếp' }).click()
  await page.getByLabel('Cảnh', { exact: true }).selectOption('S03')
  await page.getByRole('button', { name: 'Bắt đầu', exact: true }).click()
  try {
    await expect(page.locator('.live-analysis .image-plane img')).toBeVisible({ timeout: 60_000 })
    await page.getByRole('button', { name: 'Tạm dừng', exact: true }).click()
    await expect(page.getByText('Đang tạm dừng', { exact: true })).toBeVisible()
    const image = page.locator('.live-analysis .image-plane img')
    const key = await image.getAttribute('alt')
    expect(key).toMatch(/^[0-9a-f]{32}-\d+$/)
    const [snapshot, result] = await Promise.all([request.get('/sim-live/frame/' + key), request.get('/sim-live/result/' + key)])
    const row = await result.json()
    const digest = createHash('sha256').update(await snapshot.body()).digest('hex')
    expect(row.frame.sha256).toBe(digest)
    const trial = await page.evaluate(async ({ key, digest }) => {
      const samples = []
      for (let i = 0; i < 7; i++) {
        const before = performance.now()
        const reply = await fetch('/sim-live/clock', { cache: 'no-store' })
        const clock = (await reply.json()).host_monotonic_s * 1000
        samples.push({ lower: clock - performance.now(), upper: clock - before })
      }
      const started = performance.now()
      const response = await fetch('/sim-live/frame/' + key, { cache: 'no-store' })
      if (!response.ok || response.headers.get('ETag') !== '"' + digest + '"') throw Error('Unmatched packet')
      const blob = await response.blob()
      const received = performance.now()
      const element = document.querySelector<HTMLImageElement>('.live-analysis .image-plane img')
      if (!element || element.alt !== key) throw Error('Displayed JPEG changed')
      await element.decode()
      const liveBytes = await (await fetch(element.src)).arrayBuffer()
      const displayedHash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', liveBytes)))
        .map(v => v.toString(16).padStart(2, '0')).join('')
      if (displayedHash !== digest || !blob.size) throw Error('Displayed bytes differ')
      const decoded = performance.now()
      const nextRaf = await new Promise<number>(done => requestAnimationFrame(() => done(performance.now())))
      return { samples, started, received, decoded, nextRaf, displayedHash }
    }, { key: key!, digest })
    const bracket = trial.samples.reduce((best, sample) =>
      sample.upper - sample.lower < best.upper - best.lower ? sample : best)
    const origin = row.frame.source_monotonic_s * 1000
    const minAge = trial.nextRaf + bracket.lower - origin
    const maxAge = trial.nextRaf + bracket.upper - origin
    expect(minAge).toBeGreaterThanOrEqual(row.capture_response_ms - 32)
    mkdirSync(root, { recursive: true })
    writeFileSync(resolve(root, 'timing.json'), JSON.stringify({
      status: 'PASS', packet: key, jpeg_sha256: digest, device: row.model.device,
      capture_to_response_ms: row.capture_response_ms,
      capture_to_observed_browser_raf_ms: [minAge - 16, maxAge + 16],
      bracket_width_ms_including_host_timer_allowance: maxAge - minAge + 32,
      method: 'Paused-world observation of the actual displayed JPEG. Offset bound by loopback request/response; 16ms host timer allowance per edge. Browser request for the exact JPEG, checksum of DOM image bytes, decode then next RAF. Includes time since the original capture, pause, QA steps and network. Physical panel scanout NOT_RUN.',
      trial,
    }, null, 2))
  } finally {
    await request.post('/sim-live/command', { data: { action: 'stop' } })
  }
})
