import { MAX_BYTES, MAX_PIXELS } from './api'

export function fitRect(w: number, h: number, frameW: number, frameH: number, zoom = 1) {
  const scale = Math.min(frameW / w, frameH / h) * zoom
  return { width: w * scale, height: h * scale, x: (frameW - w * scale) / 2, y: (frameH - h * scale) / 2 }
}

export function sampleTimes(start: number, end: number, step: number) {
  if (![start, end, step].every(Number.isFinite) || start < 0 || step <= 0 || end <= start) {
    throw new Error('Chọn đoạn video và khoảng lấy mẫu hợp lệ.')
  }
  const count = Math.ceil((end - start) / step - 1e-8)
  if (count > 300 || end - start > 60.000001) throw new Error('Mỗi lượt tối đa 60 giây và 300 frame.')
  return Array.from({ length: count }, (_, i) => start + i * step)
}

export class RequestGate {
  private current?: AbortController
  next() {
    this.cancel()
    this.current = new AbortController()
    return this.current
  }
  owns(token: AbortController) { return token === this.current && !token.signal.aborted }
  cancel() { this.current?.abort(); this.current = undefined }
}

export async function checkImage(file: File) {
  if (!file.size) throw new Error('File ảnh rỗng.')
  if (file.size > MAX_BYTES) throw new Error('File vượt giới hạn 5 MiB.')
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
    throw new Error('Chọn ảnh tĩnh JPEG, PNG hoặc WebP.')
  }
  let bitmap: ImageBitmap
  try { bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' }) }
  catch { throw new Error('Không đọc được ảnh. Kiểm tra nội dung file.') }
  const result = { width: bitmap.width, height: bitmap.height }
  bitmap.close()
  if (result.width * result.height > MAX_PIXELS) throw new Error('Ảnh vượt giới hạn 4 megapixel.')
  return result
}

export function seek(video: HTMLVideoElement, time: number, signal: AbortSignal) {
  return new Promise<number>((resolve, reject) => {
    if (signal.aborted) { reject(signal.reason); return }
    const cleanup = () => {
      clearTimeout(timer)
      video.removeEventListener('seeked', ready)
      video.removeEventListener('error', fail)
      signal.removeEventListener('abort', abort)
    }
    const ready = () => { cleanup(); resolve(video.currentTime) }
    const fail = () => { cleanup(); reject(new Error('Không giải mã được frame video.')) }
    const abort = () => { cleanup(); reject(signal.reason) }
    const timer = setTimeout(fail, 8000)
    video.addEventListener('seeked', ready, { once: true })
    video.addEventListener('error', fail, { once: true })
    signal.addEventListener('abort', abort, { once: true })
    if (Math.abs(video.currentTime - time) < .0001 && video.readyState >= 2 && !video.seeking) ready()
    else video.currentTime = time
  })
}

export async function capture(video: HTMLVideoElement, canvas: HTMLCanvasElement) {
  const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (video.videoWidth * video.videoHeight)))
  canvas.width = Math.max(1, Math.floor(video.videoWidth * scale))
  canvas.height = Math.max(1, Math.floor(video.videoHeight * scale))
  canvas.getContext('2d')!.drawImage(video, 0, 0, canvas.width, canvas.height)
  const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', .9))
  if (!blob || blob.size > MAX_BYTES) throw new Error('Không mã hóa được frame trong giới hạn 5 MiB.')
  return { blob, width: canvas.width, height: canvas.height }
}

export function download(name: string, blob: Blob) {
  const link = document.createElement('a')
  const url = URL.createObjectURL(blob)
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
