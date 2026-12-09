import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { chromium } from 'playwright'

const origin = process.env.PRODUCT_AUDIT_ORIGIN ?? 'http://127.0.0.1:4445'
const output = process.argv[2]
if (!output) throw Error('Provide an output directory')
await mkdir(output, { recursive: true })
const browser = await chromium.launch({ channel: 'msedge' })
const context = await browser.newContext({ viewport: { width: 1366, height: 768 }, acceptDownloads: true })
const page = await context.newPage()
const rows = []
const errors = []
page.on('pageerror', e => errors.push(e.message))
const photo = name => page.screenshot({ path: join(output, name + '.png'), animations: 'disabled' })
const wait = async text => page.getByText(text, { exact: true }).first().waitFor({ timeout: 40000 })
async function open(route) {
  await page.goto(origin + '/#' + route)
  await wait('API sẵn sàng')
}
async function call(url, action) {
  const response = page.waitForResponse(r => r.url().endsWith(url) && r.request().method() === 'POST')
  await action()
  const r = await response
  assert.equal(r.status(), 200)
  return r.json()
}
try {
  await open('classification')
  await page.getByRole('searchbox').fill('STOP')
  await page.getByRole('button', { name: 'Dừng (STOP)', exact: true }).click()
  const sign = await call('/predict/sign', () => page.getByRole('button', { name: 'Phân loại', exact: true }).click())
  assert.equal(sign.predictions.length, 5)
  await photo('classification-stop')
  rows.push({ check: 'classified sign through TCP', scores: sign.predictions })
  await page.getByRole('button', { name: 'Đèn giao thông', exact: true }).click()
  await page.getByRole('button', { name: 'Đèn xanh · ban ngày', exact: true }).click()
  const light = await call('/predict/light', () => page.getByRole('button', { name: 'Phân loại', exact: true }).click())
  assert.ok(light.prediction)
  await photo('classification-light')
  rows.push({ check: 'classified light through TCP', prediction: light.prediction })

  await open('image')
  await page.getByRole('button', { name: 'Giao thông hỗn hợp · 2.6 s', exact: true }).click()
  const image = await call('/analyze/image', () => page.getByRole('button', { name: 'Phân tích ảnh', exact: true }).click())
  assert.deepEqual([image.width, image.height], [640, 360])
  assert.ok(image.detections.length)
  const box = page.locator('[data-box]').first()
  await box.waitFor()
  const labels = page.locator('.overlay text')
  const scores = page.getByRole('checkbox', { name: 'Điểm dự đoán' })
  assert.equal(await scores.isChecked(), false)
  await scores.focus()
  await page.keyboard.press('Space')
  assert.equal(await scores.isChecked(), true)
  await box.focus()
  await page.keyboard.press('Enter')
  await page.getByRole('heading', { name: /ROI đã chọn/ }).waitFor()
  assert.equal(await page.locator('[data-box]').count(), image.detections.length)
  assert.ok((await labels.allTextContents()).some(text => text.includes('D ')))
  const png = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Tải ảnh có bounding box' }).click()
  assert.ok((await png).suggestedFilename().endsWith('.png'))
  await photo('image-inspector')
  rows.push({ check: 'image, ROI, keyboard score toggle and PNG', detections: image.detections.length })

  await open('video')
  let inference = 0
  page.on('request', r => { if (r.url().endsWith('/analyze/frame') && r.method() === 'POST') inference++ })
  await page.getByRole('button', { name: 'Giao thông hỗn hợp · bản ghi RGB', exact: true }).click()
  await page.waitForFunction(() => document.querySelector('video')?.readyState >= 2)
  await page.getByRole('spinbutton', { name: 'Kết thúc (giây)' }).fill('1')
  await page.getByRole('button', { name: 'Phân tích đoạn', exact: true }).click()
  await page.getByTestId('processed-frame').waitFor({ timeout: 40000 })
  await page.getByRole('button', { name: 'Frame trước' }).waitFor()
  await page.waitForFunction(() => /4\/4/.test(document.querySelector('.video-progress')?.textContent ?? ''))
  await page.getByRole('button', { name: 'Frame trước' }).click()
  const before = inference
  await page.getByRole('button', { name: 'Frame sau' }).click()
  const json = page.waitForEvent('download')
  await page.getByRole('button', { name: 'JSONL', exact: true }).click()
  assert.ok((await json).suggestedFilename().endsWith('.jsonl'))
  assert.equal(inference, before)
  await photo('video-replay')
  rows.push({ check: 'recorded RGB, replay without new request and JSONL', inference })

  await open('research')
  await page.getByRole('heading', { name: 'Learning curves' }).waitFor()
  await photo('research-curves')
  rows.push({ check: 'research receipts and curves' })

  if (process.env.PRODUCT_TEST_LIVE === '1') {
    await open('overview')
    await page.getByRole('link', { name: 'Hành trình giao thông' }).click()
    const command = title => page.getByRole('button', { name: title, exact: true }).click()
    const mode = process.env.PRODUCT_JOURNEY_MODE ?? 'observe'
    await page.locator('.journey-mode select').selectOption(mode)
    await command('Bắt đầu')
    const camera = page.locator('.live-source img')
    await camera.waitFor({ timeout: 60000 })
    await page.locator('.live-analysis .image-plane img').waitFor({ timeout: 40000 })
    async function status() { return (await page.request.get(origin + '/sim-live/status')).json() }
    await command('Tạm dừng')
    await wait('Đang tạm dừng')
    const snapshot = await status()
    assert.equal(snapshot.drive_mode, mode)
    const shots = {}
    for (const [label, view] of [['Tài xế', 'driver'], ['Nắp ca-pô', 'hood'], ['Sơ đồ từ trên', 'overhead'], ['Sau xe', 'chase']]) {
      await command(label)
      await page.getByRole('button', { name: label, pressed: true, exact: true }).waitFor()
      await camera.waitFor()
      const r = await page.request.get(origin + '/sim-live/spectator')
      assert.equal(r.status(), 200)
      shots[view] = createHash('sha256').update(await r.body()).digest('hex')
      await photo('journey-' + view)
    }
    const after = await status()
    assert.equal(after.telemetry.tick, snapshot.telemetry.tick)
    assert.equal(after.counts.submitted, snapshot.counts.submitted)
    assert.equal(new Set(Object.values(shots)).size, 4)
    await command('Tiếp tục')
    await wait('Đang chạy')
    await command('Chạy lại')
    await camera.waitFor({ timeout: 60000 })
    await command('Dừng')
    await wait('Chưa chạy')
    rows.push({ check: 'live controls, paused spectator isolates inference', mode, shots, inferenceTick: after.telemetry.tick })
  }
  assert.deepEqual(errors, [])
} finally {
  await writeFile(join(output, 'receipt.json'), JSON.stringify({ rows, errors }, null, 2) + '\n')
  await browser.close()
}
