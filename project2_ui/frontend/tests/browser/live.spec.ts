import { createHash } from 'node:crypto'
import { mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test } from '@playwright/test'

const output = resolve(process.env.M3_BROWSER_RUN_DIR ?? '../../runs/m4/browser', 'screenshots')

test('M4 real CUDA, exact RGB replay, scene lifecycle and responsive screenshots', async ({ page, request }) => {
  test.setTimeout(150_000)
  test.skip(!process.env.M4_BROWSER_LIVE, 'An actual simulator bridge is required')
  mkdirSync(output, { recursive: true })
  const statuses = async () => (await request.get('/sim-live/status')).json()
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  await page.goto('/#simulation')
  await page.getByRole('button', { name: 'MetaDrive trực tiếp' }).click()
  await expect(page.getByText('M2-F · CUDA · FP32', { exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Bắt đầu', exact: true })).toBeEnabled()
  await page.getByLabel('Cảnh', { exact: true }).selectOption('S02')
  await page.getByRole('button', { name: 'Bắt đầu', exact: true }).click()
  try {
    await expect(page.getByText('Đang chạy', { exact: true })).toBeVisible({ timeout: 55_000 })
    await expect(page.getByAltText('Camera RGB hiện tại của MetaDrive')).toBeVisible()
    await expect.poll(async () => {
      const active = await statuses()
      return active.review.filter((entry: { world_episode: string }) => entry.world_episode === active.episode).length
    }, { timeout: 45_000 }).toBeGreaterThanOrEqual(3)
    await page.getByRole('button', { name: 'Tạm dừng', exact: true }).click()
    await expect(page.getByText('Đang tạm dừng', { exact: true })).toBeVisible()
    const paused = await statuses()
    const item = paused.review.find((entry: { world_episode: string }) => entry.world_episode === paused.episode)
    expect(item).toBeDefined()
    expect(item.scene).toBe('S02')
    const image = await request.get('/sim-live/frame/' + item.packet_id)
    const result = await (await request.get('/sim-live/result/' + item.packet_id)).json()
    expect(createHash('sha256').update(await image.body()).digest('hex')).toBe(item.sha256)
    expect(result.frame.sha256).toBe(item.sha256)
    expect(result.model.device).toBe('cuda')
    expect(result.response.timing.clock_domain).toBe('host_monotonic')
    expect(result.response.timing.source_timestamp_s).toBe(item.source_monotonic_s)
    await page.getByLabel('Lịch sử khung đã phân tích').selectOption(item.packet_id)
    await expect(page.getByText('Khung hình xem lại', { exact: true })).toBeVisible()
    await expect(page.locator('.live-analysis code')).toHaveText('#' + item.capture_seq + ' · S02')
    const objects = page.getByLabel('Danh sách đối tượng').getByRole('button')
    if (await objects.count()) {
      await objects.first().click()
      await expect(page.getByLabel('Ảnh ROI cắt theo tọa độ API')).toBeVisible()
    }
    const exported = page.waitForEvent('download')
    await page.getByRole('button', { name: 'JSONL', exact: true }).click()
    expect((await exported).suggestedFilename()).toBe('metadrive-live.jsonl')
    for (const width of [1366, 1024]) {
      await page.setViewportSize({ width, height: 768 })
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width + 1)
      await page.screenshot({ path: resolve(output, 'M4-live-' + width + '.png'), fullPage: true })
    }
    const highDpiContext = await page.context().browser()!.newContext({
      viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 2, baseURL: page.url().split('/#')[0],
    })
    try {
      const highDpi = await highDpiContext.newPage()
      await highDpi.goto('/#simulation')
      await highDpi.getByRole('button', { name: 'MetaDrive trực tiếp' }).click()
      await expect(highDpi.locator('.live-analysis code')).toBeVisible()
      await expect(highDpi.getByLabel('Cảnh', { exact: true })).toHaveValue('S02')
      await highDpi.screenshot({ path: resolve(output, 'M4-live-1920-dpr2.png'), fullPage: true })
    } finally { await highDpiContext.close() }
    expect((await statuses()).counts.captured).toBe(paused.counts.captured)
    expect((await statuses()).counts.submitted).toBe(paused.counts.submitted)
    await page.getByRole('button', { name: 'Tiếp tục', exact: true }).click()
    await expect(page.getByText('Đang chạy', { exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Chạy lại', exact: true }).focus()
    await page.keyboard.press('Enter')
    await expect.poll(async () => (await statuses()).episode, { timeout: 55_000 }).not.toBe(paused.episode)
    const nav = page.getByRole('navigation', { name: 'Điều hướng chính' })
    await nav.getByRole('link', { name: 'Tổng quan', exact: true }).click()
    await nav.getByRole('link', { name: 'Mô phỏng', exact: true }).click()
    await expect(page.getByLabel('MetaDrive trực tiếp')).toBeVisible()
    await page.getByRole('button', { name: 'Dừng', exact: true }).click()
    await expect(page.getByText('Chưa chạy', { exact: true })).toBeVisible()
    await page.getByLabel('Cảnh', { exact: true }).selectOption('S03')
    await page.getByRole('button', { name: 'Bắt đầu', exact: true }).click()
    await expect.poll(async () => (await statuses()).scene, { timeout: 55_000 }).toBe('S03')
    await expect(page.locator('.live-analysis code')).toContainText('S03', { timeout: 45_000 })
    await page.getByRole('button', { name: 'Tạm dừng', exact: true }).click()
    await expect(page.getByText('Đang tạm dừng', { exact: true })).toBeVisible()
    await page.getByLabel('Danh sách đối tượng').getByRole('button').first().click()
    await expect(page.getByLabel('Ảnh ROI cắt theo tọa độ API')).toBeVisible()
    expect(await page.locator('.live-analysis .overlay g[aria-hidden="true"] rect').evaluateAll(nodes => {
      const boxes = nodes.map(node => node.getBoundingClientRect())
      return boxes.length > 0 && boxes.every((a, i) => boxes.slice(i + 1).every(b =>
        a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top))
    })).toBe(true)
    await page.setViewportSize({ width: 1366, height: 768 })
    await page.screenshot({ path: resolve(output, 'M4-mixed-inspector.png'), fullPage: true })
    await page.getByRole('button', { name: 'Dừng', exact: true }).click()
    await expect(page.getByText('Chưa chạy', { exact: true })).toBeVisible()
    expect(errors).toEqual([])
  } finally {
    const state = (await statuses()).state
    if (['running', 'paused', 'ended', 'error'].includes(state)) {
      await request.post('/sim-live/command', { data: { action: 'stop' } })
    }
  }
})
