import { expect, test, type Page } from '@playwright/test'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'

const output = resolve('../../runs/m3/screenshots')
async function shot(page: Page, name: string, fullPage = false) {
  await mkdir(output, { recursive: true })
  await page.evaluate(() => window.scrollTo(0, 0))
  await page.screenshot({ path: resolve(output, name + '.png'), fullPage, animations: 'disabled' })
}

async function open(page: Page, route: string) {
  await page.goto('/#' + route)
  await expect(page.getByText('API sẵn sàng', { exact: true })).toBeVisible()
  await expect(page.getByText('m2h · CUDA')).toBeVisible()
}

test('J1 real sign and traffic light ROI', async ({ page }) => {
  await open(page, 'classification')
  await page.getByRole('button', { name: 'Biển STOP', exact: true }).click()
  const signResponse = page.waitForResponse(r => r.url().includes('/predict/sign') && r.request().method() === 'POST')
  await page.getByRole('button', { name: 'Phân loại', exact: true }).click()
  const sign = await (await signResponse).json()
  expect(sign.predictions.length).toBe(5)
  await expect(page.getByText(sign.model_id, { exact: true })).toBeVisible()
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
  await page.getByText('JSON gốc', { exact: true }).click()
  const [json] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Tải JSON' }).click()])
  expect(JSON.parse(await readFile((await json.path())!, 'utf8'))).toEqual(actual)
  const [png] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Tải ảnh có bounding box' }).click()])
  expect((await readFile((await png.path())!)).subarray(1,4).toString()).toBe('PNG')
})

test('J3 malformed file, model unavailable through TCP', async ({ page }) => {
  await open(page, 'image')
  await page.getByLabel('Chọn ảnh').setInputFiles({ name: 'broken.png', mimeType: 'image/png', buffer: Buffer.from('invalid media') })
  await expect(page.getByRole('alert')).toContainText('Không đọc được ảnh')
  await expect(page.getByRole('button', { name: 'Phân tích ảnh' })).toBeDisabled()
  const missing = process.env.M3_UNAVAILABLE_ORIGIN
  expect(missing).toBeTruthy()
  await page.goto(missing + '/#image')
  await expect(page.getByText('Model chưa sẵn sàng', { exact: true })).toBeVisible()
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
