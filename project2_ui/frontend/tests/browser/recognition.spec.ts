import { expect, test, type Page } from '@playwright/test'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { createServer, request as httpRequest } from 'node:http'
import type { AddressInfo } from 'node:net'
import { resolve } from 'node:path'

const output = resolve(process.env.M3_BROWSER_RUN_DIR ?? '../../runs/m3i', 'screenshots')
const profile = process.env.M3I_MODEL_PROFILE ?? 'm2f'
async function shot(page: Page, name: string, fullPage = false) {
  await mkdir(output, { recursive: true })
  await page.evaluate(() => window.scrollTo(0, 0))
  await page.screenshot({ path: resolve(output, name + '.png'), fullPage, animations: 'disabled' })
}

async function open(page: Page, route: string) {
  await page.goto('/#' + route)
  await expect(page.getByText('API sẵn sàng', { exact: true })).toBeVisible()
  await expect(page.getByText(profile + ' · CUDA')).toBeVisible()
}

test('J1 real sign and traffic light ROI', async ({ page }) => {
  await open(page, 'classification')
  await page.getByRole('button', { name: 'Biển STOP', exact: true }).click()
  const signResponse = page.waitForResponse(r => r.url().includes('/predict/sign') && r.request().method() === 'POST')
  await page.getByRole('button', { name: 'Phân loại', exact: true }).click()
  const sign = await (await signResponse).json()
  expect(sign.predictions.length).toBe(5)
  await expect(page.getByText(sign.model_id, { exact: true })).toBeVisible()
  expect(await page.locator('.top-score > div').first().evaluate(row => getComputedStyle(row).display)).toBe('flex')
  await shot(page, 'classification-1366')
  await page.getByRole('button', { name: 'Đèn giao thông', exact: true }).first().click()
  await page.getByRole('button', { name: 'Đèn giao thông', exact: true }).last().click()
  const lightResponse = page.waitForResponse(r => r.url().includes('/predict/light') && r.request().method() === 'POST')
  await page.getByRole('button', { name: 'Phân loại', exact: true }).click()
  const light = await (await lightResponse).json()
  expect(['known','unknown','rejected']).toContain(light.prediction.status)
  await expect(page.getByText(light.model, { exact: true })).toBeVisible()
  await shot(page, 'light-1366')
})

test('J2 actual upload, exact geometric box and linked inspector, JSON and PNG downloads', async ({ page }) => {
  await open(page, 'image')
  await page.getByLabel('Chọn ảnh').setInputFiles(resolve('../../runs/m3/samples/m2h_api_smoke/coco_dev_0.jpg'))
  const actualResponse = page.waitForResponse(r => r.url().endsWith('/analyze/image') && r.request().method() === 'POST')
  await page.getByRole('button', { name: 'Phân tích ảnh' }).click()
  const actual = await (await actualResponse).json()
  expect(actual.detections.length).toBeGreaterThan(0)
  const box = page.locator('[data-box="0"] .detection-outline')
  await expect(box).toBeVisible()
  const layout = await box.evaluate(el => {
    const plane = el.closest('.image-plane')!.getBoundingClientRect(), mark = el.getBoundingClientRect()
    return { scaleX: plane.width, scaleY: plane.height, dx: mark.x-plane.x, dy: mark.y-plane.y }
  })
  expect(layout.dx).toBeCloseTo(actual.detections[0].bbox_xyxy_px[0] / actual.width * layout.scaleX, 0)
  expect(layout.dy).toBeCloseTo(actual.detections[0].bbox_xyxy_px[1] / actual.height * layout.scaleY, 0)
  await page.locator('.object-list button').last().click()
  await expect(page.locator('.object-list button').last()).toHaveAttribute('aria-pressed','true')
  await page.locator('[data-box="0"]').press('Enter')
  await expect(page.locator('.object-list button').first()).toHaveAttribute('aria-pressed','true')
  await expect(page.getByLabel('Ảnh ROI cắt theo tọa độ API')).toBeVisible()
  await shot(page, 'image-1366')
  await page.getByRole('button', { name: 'Phóng to' }).click()
  await expect(page.getByText('125%', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Vừa khung' }).click()
  await page.getByRole('button', { name: 'Ẩn bounding box' }).click()
  await expect(box).toHaveCount(0)
  await page.getByRole('button', { name: 'Hiện bounding box' }).click()
  await page.getByRole('searchbox', { name: 'Tìm đối tượng' }).fill('khong-the-co-lop-nay')
  await expect(page.getByText('Bộ lọc không còn đối tượng hiển thị.')).toBeVisible()
  await page.getByRole('searchbox', { name: 'Tìm đối tượng' }).clear()
  const signRow = page.locator('.object-list button').filter({ hasText: 'Biển báo' })
  if (await signRow.count()) await signRow.first().click()
  await page.getByText('JSON gốc', { exact: true }).click()
  await shot(page, 'image-inspector-1366', true)
  await page.locator('.json-panel pre').scrollIntoViewIfNeeded()
  await shot(page, 'image-json-1366')
  const [json] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Tải JSON' }).click()])
  expect(JSON.parse(await readFile((await json.path())!, 'utf8'))).toEqual(actual)
  const [png] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Tải ảnh có bounding box' }).click()])
  const bytes = await readFile((await png.path())!)
  expect(bytes.subarray(1,4).toString()).toBe('PNG')
  expect([bytes.readUInt32BE(16), bytes.readUInt32BE(20)]).toEqual([actual.width, actual.height])
  await page.getByRole('button', { name: 'Ẩn bounding box' }).click()
  const [plain] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Tải ảnh không có bounding box' }).click()])
  expect((await readFile((await plain.path())!)).equals(bytes)).toBe(false)
})

test('J3 malformed file, model unavailable through TCP', async ({ page }) => {
  await open(page, 'image')
  await page.getByLabel('Chọn ảnh').setInputFiles({ name: 'broken.png', mimeType: 'image/png', buffer: Buffer.from('invalid media') })
  await expect(page.getByRole('alert')).toContainText('Không đọc được ảnh')
  await expect(page.getByRole('button', { name: 'Phân tích ảnh' })).toBeDisabled()
  const missing = process.env.M3_UNAVAILABLE_ORIGIN
  expect(missing).toBeTruthy()
  await page.goto(missing + '/#image')
  await expect(page.getByText('Model sẵn sàng một phần', { exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Phân tích ảnh' })).toBeDisabled()
  const response = await page.request.post(missing + '/analyze/image', {
    multipart: { file: { name: 'input.png', mimeType: 'image/png', buffer: Buffer.from('none') } },
  })
  expect(response.status()).toBe(503)
})

test('J4 video from local file, exact frame identity, pause/resume/seek and export', async ({ page }) => {
  await open(page, 'video')
  await page.getByLabel('Chọn video').setInputFiles(resolve('../../runs/m3/demo/simulator.mp4'))
  await expect(page.getByRole('button', { name: 'Phân tích đoạn' })).toBeEnabled()
  await page.getByLabel('Kết thúc (giây)').fill('1.5')
  const metrics = await page.context().newCDPSession(page)
  const before = await metrics.send('Runtime.getHeapUsage')
  const calls: { episode: string; frame: number; t: number }[] = []
  let concurrent = 0, high = 0
  page.on('request', req => { if (req.url().endsWith('/analyze/frame')) { concurrent++; high = Math.max(concurrent, high) } })
  page.on('requestfinished', req => { if (req.url().endsWith('/analyze/frame')) concurrent-- })
  page.on('response', async r => {
    if (r.url().endsWith('/analyze/frame') && r.ok()) {
      const x = await r.json()
      calls.push({ episode: x.frame.episode_id, frame: x.frame.frame_id, t: x.timing.source_timestamp_s })
    }
  })
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await expect(page.getByTestId('processed-frame')).toContainText('Frame')
  await page.getByRole('button', { name: 'Tạm dừng', exact: true }).click()
  await expect(page.getByText(/Đã tạm dừng/)).toBeVisible()
  await page.getByRole('button', { name: 'Tiếp tục' }).click()
  await expect(page.getByText(/6\/6 frame.*Đã hoàn tất/)).toBeVisible()
  expect(high).toBe(1)
  expect(calls.map(row => row.frame)).toEqual([0,1,2,3,4,5])
  expect(calls.map(row => row.t)).toEqual([0,.25,.5,.75,1,1.25])
  expect(new Set(calls.map(row => row.episode)).size).toBe(1)
  await expect(page.getByTestId('processed-frame')).toHaveText('Frame 5 · 1.25 s')
  const [exported] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'JSONL', exact: true }).click()])
  const raw = await readFile((await exported.path())!, 'utf8')
  const lines = raw.trim().split('\n').map(line => JSON.parse(line))
  expect(lines[0].received).toBe(6)
  expect(lines[6].response.frame.frame_id).toBe(5)
  expect(lines[6].response.timing.source_timestamp_s).toBe(1.25)
  await page.evaluate(() => window.scrollTo(0, 0))
  await expect(page.getByRole('button', { name: 'JSONL', exact: true })).toBeInViewport()
  await shot(page, 'video-1366')
  await page.getByRole('slider', { name: 'Vị trí video' }).press('Home')
  await expect(page.getByTestId('processed-frame')).toHaveCount(0)
  await page.getByLabel('Kết thúc (giây)').fill('.5')
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await expect(page.getByText(/2\/2 frame.*Đã hoàn tất/)).toBeVisible()
  expect(calls[6].episode).not.toBe(calls[0].episode)
  const after = await metrics.send('Runtime.getHeapUsage')
  await metrics.detach()
  await writeFile(resolve(output, '../video_acceptance.json'), JSON.stringify({
    interval_s: .25, accepted_frames: lines[0].received, source_size_wh: lines[0].source_size_wh,
    actual_media_timestamps_s: calls.slice(0, 6).map(row => row.t),
    max_in_flight: high, measured_frames_per_second: lines[0].measured_frames_per_second,
    exported_bytes: Buffer.byteLength(raw), sha256: createHash('sha256').update(raw).digest('hex'),
    seek_new_episode: true,
    browser_page_v8_heap_bytes: { before: before.usedSize, after: after.usedSize },
  }) + '\n')
  await writeFile(resolve(output, '../video_acceptance.jsonl'), raw)
})

test('J5 actual research provenance and live registry at high DPI', async ({ browser }) => {
  const page = await browser.newPage({ baseURL: process.env.M3_BROWSER_ORIGIN ?? 'http://127.0.0.1:5173',
    viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 2 })
  await open(page, 'overview')
  await shot(page, 'overview-1920-dpr2')
  await page.getByRole('link', { name: 'Nghiên cứu & Model' }).click()
  await expect(page.getByRole('heading', { name: 'TPNet · Ablation H3' })).toBeVisible()
  await expect(page.getByText('8,9%', { exact: true })).toBeVisible()
  await expect(page.getByText(/Bosch fresh test bị chặn/)).toBeVisible()
  await expect(page.getByText(/RTX 3050 Ti.*Uvicorn TCP/)).toBeVisible()
  await page.getByText('Nguồn và SHA-256 của bằng chứng').click()
  await expect(page.getByText('results/m2h/h3_ablation.json', { exact: true })).toBeVisible()
  await shot(page, 'research-1920-dpr2', true)
  await page.getByRole('button', { name: 'Model registry' }).click()
  await expect(page.getByText('ac23387a5e1fb4cc9d0c34c42d5a3eaf9a22c2d7714ce1631f3bfd7ae16a208c')).toBeVisible()
  await shot(page, 'registry-1920-dpr2', true)
  await page.close()
})

test('J6 recorded MetaDrive RGB uses frame API and responsive inspector', async ({ page }) => {
  await open(page, 'simulation')
  await page.getByRole('button', { name: 'Mẫu MetaDrive' }).click()
  await expect(page.getByRole('button', { name: 'Phân tích đoạn' })).toBeEnabled()
  await page.getByLabel('Kết thúc (giây)').fill('.5')
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await expect(page.getByText(/2\/2 frame.*Đã hoàn tất/)).toBeVisible()
  await expect(page.getByTestId('processed-frame')).toHaveText('Frame 1 · 0.25 s')
  await shot(page, 'simulation-1366')
  await page.setViewportSize({ width: 1024, height: 768 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(1024)
})

test('J7 EXIF-oriented upload and pixel mapping at DPR 2', async ({ browser }) => {
  const page = await browser.newPage({ baseURL: process.env.M3_BROWSER_ORIGIN ?? 'http://127.0.0.1:5173',
    viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 2 })
  await open(page, 'image')
  await page.getByLabel('Chọn ảnh').setInputFiles(resolve('../../runs/m3/demo/exif-test.jpg'))
  const response = page.waitForResponse(r => r.url().endsWith('/analyze/image') && r.request().method() === 'POST')
  await page.getByRole('button', { name: 'Phân tích ảnh' }).click()
  const actual = await (await response).json()
  expect([actual.width, actual.height]).toEqual([640, 480])
  const box = page.locator('[data-box="0"] .detection-outline')
  await expect(box).toBeVisible()
  const layout = await box.evaluate(el => {
    const image = el.closest('.image-plane')!.querySelector('img')!
    const plane = image.getBoundingClientRect(), mark = el.getBoundingClientRect()
    return { dpr: devicePixelRatio, w: plane.width, h: plane.height, dx: mark.x - plane.x, dy: mark.y - plane.y,
      natural: [image.naturalWidth, image.naturalHeight] }
  })
  expect(layout.dpr).toBe(2)
  expect(layout.natural).toEqual([actual.width, actual.height])
  expect(layout.dx).toBeCloseTo(actual.detections[0].bbox_xyxy_px[0] / actual.width * layout.w, 0)
  expect(layout.dy).toBeCloseTo(actual.detections[0].bbox_xyxy_px[1] / actual.height * layout.h, 0)
  await shot(page, 'image-1920-dpr2')
  await page.close()
})

test('J8 cancelling a pending real frame cannot replace current results', async ({ page }) => {
  await open(page, 'video')
  await page.getByRole('button', { name: 'Mẫu MetaDrive' }).click()
  await expect(page.getByRole('button', { name: 'Phân tích đoạn' })).toBeEnabled()
  const pending = page.waitForRequest(r => r.url().endsWith('/analyze/frame'))
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await pending
  await page.getByRole('button', { name: 'Hủy lượt' }).click()
  await expect(page.getByText(/Đã hủy/)).toBeVisible()
  await page.getByLabel('Kết thúc (giây)').fill('.25')
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await expect(page.getByText(/1\/1 frame.*Đã hoàn tất/)).toBeVisible()
  await expect(page.getByTestId('processed-frame')).toHaveText('Frame 0 · 0.00 s')
})

test('R1 lost connection and malformed registry preserve the image, selection and filters', async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 })
  await open(page, 'image')
  await shot(page, 'empty-1024')
  await page.getByLabel('Chọn ảnh').setInputFiles(resolve('../../runs/m3/samples/m2h_api_smoke/coco_dev_0.jpg'))
  await page.getByRole('button', { name: 'Phân tích ảnh' }).click()
  const objects = page.locator('.object-list button')
  await objects.first().click()
  await expect(objects.first()).toHaveAttribute('aria-pressed', 'true')
  await page.getByRole('searchbox', { name: 'Tìm đối tượng' }).fill('Xe')
  const plane = page.locator('.image-plane img')
  const original = await plane.getAttribute('src')
  await shot(page, 'image-1024')
  // Controlled GET faults only; underlying inference and recovery use the real service.
  await page.route('**/models', route => route.abort('connectionfailed'))
  await expect(page.locator('.status-pill')).toHaveText('API ngoại tuyến')
  await expect(plane).toHaveAttribute('src', original!)
  await expect(objects.first()).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByRole('searchbox', { name: 'Tìm đối tượng' })).toHaveValue('Xe')
  await expect(page.getByRole('button', { name: 'Phân tích ảnh' })).toBeDisabled()
  await shot(page, 'offline-1024', true)
  await page.unroute('**/models')
  await page.route('**/models', route => route.fulfill({ json: { sign: 'malformed' } }))
  await page.getByRole('button', { name: 'Kết nối lại' }).click()
  await expect(page.locator('.status-pill')).toHaveText('Registry sai hợp đồng')
  await expect(plane).toHaveAttribute('src', original!)
  await shot(page, 'contract-1024', true)
  await page.unroute('**/models')
  await page.getByRole('button', { name: 'Kết nối lại' }).click()
  await expect(page.locator('.status-pill')).toHaveText('API sẵn sàng')
  await expect(page.getByLabel('Ảnh ROI cắt theo tọa độ API')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Phân tích ảnh' })).toBeEnabled()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(1024)
})

test('R1 partial runtime keeps the verified LightCNN ROI usable', async ({ page }) => {
  await page.goto(process.env.M3_UNAVAILABLE_ORIGIN + '/#classification')
  await expect(page.locator('.status-pill')).toHaveText('Model sẵn sàng một phần')
  await page.getByRole('button', { name: 'Biển STOP', exact: true }).click()
  await expect(page.getByRole('button', { name: 'Phân loại', exact: true })).toBeDisabled()
  await page.getByRole('button', { name: 'Đèn giao thông', exact: true }).first().click()
  await page.getByRole('button', { name: 'Đèn giao thông', exact: true }).last().click()
  const response = page.waitForResponse(r => r.url().endsWith('/predict/light'))
  await page.getByRole('button', { name: 'Phân loại', exact: true }).click()
  expect((await response).ok()).toBe(true)
  await expect(page.locator('.signal-result')).toBeVisible()
  await shot(page, 'partial-light-1366')
})

test('R2 replay shows the exact uploaded snapshots without sending inference', async ({ page }) => {
  const posted: string[] = []
  await page.exposeFunction('recordReplayDigest', (digest: string) => posted.push(digest))
  await page.addInitScript(() => {
    type TestWindow = Window & { recordReplayDigest: (digest: string) => Promise<void> }
    const original = window.fetch.bind(window)
    window.fetch = async (url, init) => {
      if (String(url) === '/analyze/frame' && init?.body instanceof FormData) {
        const file = init.body.get('file')
        if (file instanceof Blob) {
          const bytes = await crypto.subtle.digest('SHA-256', await file.arrayBuffer())
          const digest = Array.from(new Uint8Array(bytes)).map(x => x.toString(16).padStart(2, '0')).join('')
          await (window as unknown as TestWindow).recordReplayDigest(digest)
        }
      }
      return original(url, init)
    }
  })
  await open(page, 'video')
  await page.getByLabel('Chọn video').setInputFiles(resolve('../../runs/m3/demo/simulator.mp4'))
  await page.getByLabel('Kết thúc (giây)').fill('.75')
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await expect(page.getByText(/3\/3 frame.*Đã hoàn tất/)).toBeVisible()
  expect(posted).toHaveLength(3)
  await page.getByRole('button', { name: 'Frame trước' }).click()
  await expect(page.getByTestId('processed-frame')).toHaveText('Frame 1 · 0.25 s')
  const snapshot = await page.locator('.image-plane img').evaluate(async el => {
    const data = await (await fetch((el as HTMLImageElement).src)).arrayBuffer()
    const sha = await crypto.subtle.digest('SHA-256', data)
    return Array.from(new Uint8Array(sha)).map(x => x.toString(16).padStart(2, '0')).join('')
  })
  expect(snapshot).toBe(posted[1])
  await expect(page.locator('.overlay [aria-label*="Dừng (STOP)"]')).toBeVisible()
  await expect(page.getByLabel('Ảnh ROI cắt theo tọa độ API')).toBeVisible()
  await shot(page, 'replay-1366', true)
  await page.getByRole('button', { name: 'Frame sau' }).click()
  await expect(page.getByTestId('processed-frame')).toHaveText('Frame 2 · 0.50 s')
  await page.getByRole('slider', { name: 'Timeline frame đã xử lý' }).press('Home')
  await expect(page.getByTestId('processed-frame')).toHaveText('Frame 0 · 0.00 s')
  await page.getByRole('button', { name: 'Phát replay' }).click()
  await expect(page.getByRole('button', { name: 'Tạm dừng replay' })).toBeVisible()
  await page.getByRole('button', { name: 'Tạm dừng replay' }).click()
  await page.getByRole('button', { name: 'Nguồn', exact: true }).click()
  await expect(page.locator('.overlay')).toHaveCount(0)
  expect(posted).toHaveLength(3)
  await page.getByLabel('Chọn video').setInputFiles(resolve('../../runs/m3r/original-artwork.mp4'))
  await expect(page.getByRole('button', { name: 'JSONL', exact: true })).toHaveCount(0)
  await page.getByLabel('Kết thúc (giây)').fill('.25')
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await expect(page.getByText(/1\/1 frame.*Đã hoàn tất/)).toBeVisible()
})

test('R2 queue saturation fault keeps accepted frames and resumes in a distinct episode', async ({ page }) => {
  await open(page, 'video')
  await page.getByRole('button', { name: 'Mẫu MetaDrive' }).click()
  await expect(page.getByRole('button', { name: 'Phân tích đoạn' })).toBeEnabled()
  await page.getByLabel('Kết thúc (giây)').fill('.75')
  let frame = 0
  await page.route('**/analyze/frame', async route => {
    frame++
    if (frame === 2) {
      await route.fulfill({ status: 503, headers: { 'X-Traffic-Error': 'queue_full' },
        json: { detail: 'Perception inference queue is full' } })
    } else await route.continue()
  })
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await expect(page.getByRole('alert')).toContainText('Hàng đợi đầy')
  await expect(page.getByText(/1\/3 frame.*Cần phiên/)).toBeVisible()
  await page.getByRole('button', { name: 'Tiếp tục bằng phiên mới' }).click()
  await expect(page.getByText(/3\/3 frame.*Đã hoàn tất/)).toBeVisible()
  const [file] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'JSON', exact: true }).click()])
  const data = JSON.parse(await readFile((await file.path())!, 'utf8'))
  expect(data.segments.map((segment: { first_sample_index: number }) => segment.first_sample_index)).toEqual([0, 1])
  expect(data.frames.map((row: { response: { frame: { frame_id: number } } }) => row.response.frame.frame_id)).toEqual([0, 0, 1])
  expect(data.frames.map((row: { sample_index: number }) => row.sample_index)).toEqual([0, 1, 2])
})

test('R2 real short-TTL Uvicorn preserves pre-expiry frames and requires a new episode', async ({ page }) => {
  test.setTimeout(105_000)
  const ttl = process.env.M3_TTL_API
  expect(ttl).toBeTruthy()
  await page.route(/\/(models|analyze\/frame)$/, async route => {
    const response = await route.fetch({ url: new URL(new URL(route.request().url()).pathname, ttl).href, timeout: 55_000 })
    await route.fulfill({ response })
  })
  await page.goto('/#video')
  await expect(page.locator('.status-pill')).toHaveText('API sẵn sàng')
  await page.getByRole('button', { name: 'Mẫu MetaDrive' }).click()
  await expect(page.getByRole('button', { name: 'Phân tích đoạn' })).toBeEnabled()
  await page.getByLabel('Kết thúc (giây)').fill('.5')
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await page.getByRole('button', { name: 'Tạm dừng', exact: true }).click()
  await expect(page.getByText(/1\/2 frame.*Đã tạm dừng/)).toBeVisible({ timeout: 35_000 })
  await page.waitForTimeout(10_500)
  const expired = page.waitForResponse(res => res.url().endsWith('/analyze/frame') && res.status() === 409)
  await page.getByRole('button', { name: 'Tiếp tục', exact: true }).click()
  expect((await expired).headers()['x-traffic-error']).toBe('tracking_conflict')
  await expect(page.getByText(/1\/2 frame.*Cần phiên/)).toBeVisible()
  await page.getByRole('button', { name: 'Tiếp tục bằng phiên mới' }).click()
  await expect(page.getByText(/2\/2 frame.*Đã hoàn tất/)).toBeVisible({ timeout: 35_000 })
  await expect(page.getByTestId('processed-frame')).toHaveText('Frame 1 · 0.25 s')
})

test('R1 backend-instance change ends old video continuity without renaming old results', async ({ page }) => {
  const alternate = process.env.M3_TTL_API
  expect(alternate).toBeTruthy()
  await open(page, 'video')
  await page.getByRole('button', { name: 'Mẫu MetaDrive' }).click()
  await page.getByLabel('Kết thúc (giây)').fill('.5')
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await page.getByRole('button', { name: 'Tạm dừng', exact: true }).click()
  await expect(page.getByText(/1\/2 frame.*Đã tạm dừng/)).toBeVisible()
  await page.route('**/models', async route => {
    await route.fulfill({ response: await route.fetch({ url: new URL('/models', alternate).href }) })
  })
  await expect(page.locator('.profile-pill')).toHaveText(profile + ' · CPU')
  await expect(page.getByText(/1\/2 frame.*Phiên API đã đổi/)).toBeVisible()
  await expect(page.locator('.scene-meta')).toContainText(profile + ' · phiên trước')
  const [file] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'JSON', exact: true }).click()])
  const data = JSON.parse(await readFile((await file.path())!, 'utf8'))
  expect(data.provenance.device).toBe('cuda')
  expect(data.provenance.profile).toBe(profile)
  await expect(page.getByRole('button', { name: 'Phân tích đoạn' })).toBeEnabled()
})

test('R2 transient outage while paused keeps video and its accepted episode', async ({ page }) => {
  await open(page, 'video')
  await page.getByLabel('Chọn video').setInputFiles(resolve('../../runs/m3r/original-artwork.mp4'))
  await expect(page.getByRole('button', { name: 'Phân tích đoạn' })).toBeEnabled()
  await page.getByLabel('Kết thúc (giây)').fill('.5')
  await page.getByRole('button', { name: 'Phân tích đoạn' }).click()
  await page.getByRole('button', { name: 'Tạm dừng', exact: true }).click()
  await expect(page.getByText(/1\/2 frame.*Đã tạm dừng/)).toBeVisible()
  await page.route('**/models', route => route.abort('connectionfailed'))
  await expect(page.locator('.status-pill')).toHaveText('API ngoại tuyến')
  await expect(page.getByTestId('processed-frame')).toHaveText('Frame 0 · 0.00 s')
  await expect(page.getByRole('button', { name: 'Tiếp tục', exact: true })).toBeDisabled()
  await page.unroute('**/models')
  await page.getByRole('button', { name: 'Kết nối lại' }).click()
  await expect(page.locator('.status-pill')).toHaveText('API sẵn sàng')
  await page.getByRole('button', { name: 'Tiếp tục', exact: true }).click()
  await expect(page.getByText(/2\/2 frame.*Đã hoàn tất/)).toBeVisible()
  const [file] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'JSON', exact: true }).click()])
  const data = JSON.parse(await readFile((await file.path())!, 'utf8'))
  expect(data.segments).toHaveLength(1)
  expect(data.frames[1].response.frame.frame_id).toBe(1)
})

test('I3 verified final research and active F registry appear in the real application', async ({ page }) => {
  await open(page, 'research')
  const receiptResponse = await page.request.get('/demo/profile-receipt')
  expect(receiptResponse.ok()).toBe(true)
  const receipt = await receiptResponse.json()
  expect(receipt.profile).toBe('m2f')
  expect(receipt.freeze.commit).toBe('3c3c8a819400a2b34b91437be7f6dc9c26ca5562')
  expect(Object.keys(receipt.models)).toHaveLength(5)
  await expect(page.getByRole('heading', { name: 'Mô hình cuối M2-F' })).toBeVisible()
  await expect(page.getByText('29.400', { exact: true })).toBeVisible()
  await expect(page.getByRole('img', { name: 'Learning curves TPNet-M tổng quát' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'COCO · so sánh trên 600 ảnh confirmation' })).toBeVisible()
  await expect(page.getByText('Bằng chứng M2-F', { exact: true })).toHaveCount(0)
  await expect(page.getByText('53,8%', { exact: true })).toBeVisible()
  await page.getByText('Kết quả theo lớp · M2-H → M2-F', { exact: true }).click()
  await expect(page.getByText('Xe buýt', { exact: true })).toBeVisible()
  await shot(page, 'final-research-1366', true)
  await page.getByRole('button', { name: 'Model registry' }).click()
  await expect(page.getByText(receipt.models.general, { exact: true })).toBeVisible()
  await expect(page.getByText('Freeze khớp registry đang chạy', { exact: false })).toBeVisible()
})

test('I5 actual H rollback keeps the prior F image result until explicit re-analysis', async ({ page }) => {
  const historical = process.env.M3I_H_API
  expect(historical).toBeTruthy()
  const studio = process.env.M3_BROWSER_ORIGIN ?? 'http://127.0.0.1:4193'
  let backend = studio
  // Stream the actual multipart body through a loopback switch. CDP interception can omit file-backed bytes.
  const proxy = createServer((input, output) => {
    const path = input.url ?? '/'
    const target = new URL(path, /^\/(models|analyze\/image|demo\/)/.test(path) ? backend : studio)
    const outgoing = httpRequest(target, { method: input.method, headers: { ...input.headers, host: target.host } }, incoming => {
      output.writeHead(incoming.statusCode ?? 502, incoming.headers)
      incoming.pipe(output)
    })
    outgoing.on('error', () => { if (!output.headersSent) output.writeHead(502); output.end() })
    input.pipe(outgoing)
  })
  await new Promise<void>(done => proxy.listen(0, '127.0.0.1', done))
  try {
    await page.goto('http://127.0.0.1:' + (proxy.address() as AddressInfo).port + '/#image')
    await expect(page.locator('.profile-pill')).toHaveText('m2f · CUDA')
    await page.getByLabel('Chọn ảnh').setInputFiles(resolve('../../runs/m3i/samples/m2f_api_smoke/coco_dev_0.jpg'))
    await page.getByRole('button', { name: 'Phân tích ảnh' }).click()
    await expect(page.locator('.scene-meta')).toContainText('m2f')
    const original = await page.locator('.image-plane img').getAttribute('src')
    backend = historical!
    await expect(page.locator('.profile-pill')).toHaveText('m2h · CPU')
    await expect(page.locator('.scene-meta')).toContainText('m2f · phiên trước')
    await expect(page.locator('.image-plane img')).toHaveAttribute('src', original!)
    const response = page.waitForResponse(item => item.url().endsWith('/analyze/image') && item.request().method() === 'POST')
    await page.getByRole('button', { name: 'Phân tích ảnh' }).click()
    const result = await response
    expect(result.status()).toBe(200)
    expect((await result.json()).model_versions).toContain('tpnet-tpnet-m-general-v1')
    await expect(page.locator('.scene-meta')).toContainText('m2h')
    await expect(page.locator('.scene-meta')).not.toContainText('phiên trước')
    await shot(page, 'rollback-h-1366')
  } finally {
    proxy.close()
    proxy.closeAllConnections()
  }
})
