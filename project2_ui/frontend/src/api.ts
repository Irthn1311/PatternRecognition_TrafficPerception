export type JsonObject = Record<string, unknown>
export type Readiness = 'ready' | 'missing' | 'invalid' | 'unavailable'

export type Model = {
  status: Readiness
  model_id?: string
  sha256?: string | null
  device?: string
  labels?: string[]
  threshold?: number
}

export type Registry = {
  instance_id: string
  supported_profiles?: string[]
  sign: Model
  light: Model
  full_frame: Model & {
    available_categories: string[]
    profile?: string
    precision?: string
    model_versions?: string[]
    models?: Record<string, { sha256?: string | null; external_pretrained?: boolean }>
    scratch_primary?: boolean
  }
}

export type Sample = {
  id: string
  name: string
  source: string
  kind: 'image' | 'sign' | 'light' | 'video'
  url: string
  thumbnail?: string
  tags?: string[]
  license?: string
}

export type Detection = {
  bbox_xyxy_px: [number, number, number, number]
  coarse_class: string
  detector_score: number
  classifier_status: string
  classifier_label: string | null
  classifier_score: number | null
  track_id: string | null
  model_id: string
  calibrated_range?: { value_m?: number | null; valid?: boolean }
}

export type Scene = {
  status: 'ok'
  width: number
  height: number
  latency_ms: number
  model_versions: string[]
  frame: { frame_id: number; episode_id: string; source: string }
  detections: Detection[]
  temporal?: { track_id: string; status: string; label: string | null; observed: boolean }[]
  timing?: { source_timestamp_s: number | null; clock_domain: string; stale_for_fusion: boolean }
}

export type Classification = {
  predictions?: { class_id: number; label: string; score: number }[]
  prediction?: { label: string | null; raw_label: string; status: string; score: number }
  model?: string
  model_id?: string
  sha256: string
}

export const MAX_BYTES = 5 * 1024 * 1024
export const MAX_PIXELS = 4_000_000

export const object = (value: unknown): value is JsonObject =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
const str = (v: unknown): v is string => typeof v === 'string'
const number = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const score = (v: unknown) => number(v) && v >= 0 && v <= 1
const strings = (v: unknown): v is string[] => Array.isArray(v) && v.every(str)
const label = (v: unknown) => v === null || str(v)
const id = (v: unknown): v is number => number(v) && Number.isInteger(v) && v >= 0
const identifier = (v: unknown): v is string => str(v) && v.trim().length > 0 && v.length <= 256
const hash = (v: unknown): v is string => str(v) && /^[a-f0-9]{64}$/i.test(v)
const status = (v: unknown): v is Readiness => str(v) && ['ready', 'missing', 'invalid', 'unavailable'].includes(v)

export type Reachability = 'checking' | 'online' | 'offline' | 'contract' | 'error'
export type Runtime = { registry: Registry | null; connection: Reachability }
export type Provenance = {
  instance_id: string
  profile: string
  device?: string
  model_versions: string[]
  hashes: Record<string, string>
}

export function provenance(registry: Registry, task: 'sign' | 'light' | 'full_frame'): Provenance {
  const model = registry[task]
  const entries = task === 'full_frame' ?
    [...Object.entries(registry.full_frame.models ?? {}), ['sign', registry.sign], ['light', registry.light]] as
      [string, { sha256?: string | null }][] : [[task, model]] as [string, Model][]
  return { instance_id: registry.instance_id, profile: registry.full_frame.profile ?? '—',
    device: model.device ?? (task === 'full_frame' ? undefined : registry.full_frame.device),
    model_versions: task === 'full_frame' ? registry.full_frame.model_versions ?? [] : model.model_id ? [model.model_id] : [],
    hashes: Object.fromEntries(entries.filter(([, row]) => hash(row.sha256))
      .sort(([a], [b]) => a.localeCompare(b)).map(([name, row]) => [name, row.sha256!])) }
}

export const ready = ({ registry, connection }: Runtime, task: 'sign' | 'light' | 'full_frame') =>
  connection === 'online' && registry?.[task].status === 'ready'

export function runtimeKey(registry: Registry | null, task: 'sign' | 'light' | 'full_frame') {
  return registry ? JSON.stringify(provenance(registry, task)) : ''
}

export class ContractError extends Error {}

export class ApiError extends Error {
  constructor(public readonly code: number, message: string, public readonly reason?: string) { super(message) }
}

export async function request(path: string, body?: FormData, signal?: AbortSignal,
  expected?: Provenance, timeoutMs = 55_000): Promise<unknown> {
  const timeout = AbortSignal.timeout(timeoutMs)
  try {
    const response = await fetch(path, {
      method: body ? 'POST' : 'GET', body, cache: 'no-store',
      headers: expected ? { 'X-Traffic-Instance': expected.instance_id } : undefined,
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    })
    if (!response.ok) {
      const detail: unknown = await response.json().catch(() => null)
      const reason = response.headers.get('X-Traffic-Error') ?? undefined
      const hints: Record<number, string> = {
        409: reason === 'instance_changed' ? 'API đã khởi động lại. Chờ kết nối và gửi yêu cầu mới.' :
          'Phiên theo dõi đã hết hạn hoặc bị gián đoạn.',
        413: 'File vượt giới hạn 5 MiB.',
        422: 'Ảnh hoặc dữ liệu yêu cầu không hợp lệ.',
        503: reason === 'queue_full' ? 'Hàng đợi đầy. Thử lại sau khi API xử lý xong.' : 'Model chưa sẵn sàng.',
      }
      throw new ApiError(response.status, (hints[response.status] ?? 'API trả lỗi') +
        (object(detail) && str(detail.detail) ? ' · ' + detail.detail : ''), reason)
    }
    if (expected && response.headers.get('X-Traffic-Instance') !== expected.instance_id) {
      throw new ApiError(409, 'Phản hồi đến từ phiên API khác. Gửi một yêu cầu mới.', 'instance_changed')
    }
    try { return await response.json() }
    catch (error) {
      if (timeout.aborted || signal?.aborted) throw error
      throw new ContractError('API trả nội dung khác JSON.')
    }
  } catch (error) {
    if (signal?.aborted || error instanceof ApiError) throw error
    if (timeout.aborted) throw new ApiError(0, 'Hết thời gian chờ phản hồi từ API.')
    if (error instanceof TypeError) throw new ApiError(0, 'Không kết nối được API local.')
    throw error
  }
}

function model(value: unknown, roi = false) {
  return object(value) && status(value.status) &&
    [value.device, value.model_id].every(v => v === undefined || identifier(v)) &&
    (value.sha256 === undefined || value.sha256 === null || hash(value.sha256)) &&
    (value.status !== 'ready' || (roi ? identifier(value.model_id) && hash(value.sha256) : value.sha256 !== null)) &&
    (value.labels === undefined || strings(value.labels)) &&
    (value.threshold === undefined || score(value.threshold))
}

export function parseRegistry(value: unknown): Registry {
  if (!object(value) || !model(value.sign, true) || !model(value.light, true) || !model(value.full_frame) ||
      !object(value.full_frame) || !strings(value.full_frame.available_categories) ||
      !identifier(value.instance_id) ||
      (value.supported_profiles !== undefined && (!Array.isArray(value.supported_profiles) ||
        !value.supported_profiles.every(identifier))) ||
      ![value.full_frame.profile, value.full_frame.precision].every(v => v === undefined || identifier(v)) ||
      (value.full_frame.status === 'ready' && !identifier(value.full_frame.profile)) ||
      (value.full_frame.model_versions !== undefined && (!Array.isArray(value.full_frame.model_versions) ||
        !value.full_frame.model_versions.every(identifier))) ||
      (value.full_frame.models !== undefined && (!object(value.full_frame.models) ||
        !Object.values(value.full_frame.models).every(row => object(row) &&
          (hash(row.sha256) || (value.full_frame as JsonObject).status !== 'ready' && (row.sha256 === null || row.sha256 === undefined)) &&
          (row.external_pretrained === undefined || typeof row.external_pretrained === 'boolean'))))) {
    throw new ContractError('Dữ liệu registry không hợp lệ.')
  }
  return value as Registry
}

export async function getRegistry(signal?: AbortSignal): Promise<Registry> {
  return parseRegistry(await request('/models', undefined, signal, undefined, 2200))
}

export async function checkHealth(signal: AbortSignal) {
  const value = await request('/health', undefined, signal, undefined, 1200).catch(() => null)
  return object(value) && value.status === 'ok'
}

export async function getSamples(signal: AbortSignal): Promise<Sample[]> {
  const value = await request('/demo/samples', undefined, signal)
  if (!Array.isArray(value) || !value.every(item => object(item) &&
      str(item.id) && str(item.name) && str(item.source) && str(item.url) &&
      item.url === '/demo/samples/' + item.id && ['image', 'sign', 'light', 'video'].includes(String(item.kind)) &&
      (item.thumbnail === undefined || item.thumbnail === item.url || item.thumbnail === item.url + '/thumbnail') &&
      (item.tags === undefined || strings(item.tags)) && (item.license === undefined || str(item.license)))) {
    throw new Error('Danh mục mẫu không hợp lệ.')
  }
  return value as Sample[]
}

export function parseScene(value: unknown): Scene {
  if (!object(value) || value.status !== 'ok' || !id(value.width) || !id(value.height) ||
      !value.width || !value.height || !number(value.latency_ms) || !strings(value.model_versions) ||
      !object(value.frame) || !id(value.frame.frame_id) || !str(value.frame.episode_id) || !str(value.frame.source) ||
      !Array.isArray(value.detections)) throw new Error('Kết quả toàn cảnh không hợp lệ.')
  const width = value.width, height = value.height
  for (const row of value.detections) {
    if (!object(row) || !str(row.coarse_class) || !score(row.detector_score) ||
        !str(row.model_id) || !['known', 'unknown', 'rejected', 'not_run'].includes(String(row.classifier_status)) ||
        !label(row.classifier_label) || !(row.classifier_score === null || score(row.classifier_score)) ||
        !label(row.track_id) || !Array.isArray(row.bbox_xyxy_px) || row.bbox_xyxy_px.length !== 4 ||
        !row.bbox_xyxy_px.every(id)) throw new Error('Đối tượng trả về không hợp lệ.')
    const [x1, y1, x2, y2] = row.bbox_xyxy_px as number[]
    if (!(x1 < x2 && y1 < y2 && x2 <= width && y2 <= height)) throw new Error('API trả hộp vượt kích thước ảnh.')
  }
  if (value.temporal !== undefined && (!Array.isArray(value.temporal) || !value.temporal.every(row =>
    object(row) && str(row.track_id) && str(row.status) && label(row.label) && typeof row.observed === 'boolean'))) {
    throw new Error('Dữ liệu temporal không hợp lệ.')
  }
  if (value.timing !== undefined && (!object(value.timing) || !str(value.timing.clock_domain) ||
    !(number(value.timing.source_timestamp_s) || value.timing.source_timestamp_s === null))) {
    throw new Error('Mốc thời gian frame không hợp lệ.')
  }
  return value as Scene
}

function upload(blob: Blob, filename: string) {
  const form = new FormData()
  form.append('file', blob, filename)
  return form
}

function checkVersions(scene: Scene, expected: Provenance) {
  if (expected.model_versions.length && JSON.stringify(scene.model_versions) !== JSON.stringify(expected.model_versions)) {
    throw new ContractError('Phiên bản model trong kết quả khác registry lúc gửi.')
  }
  return scene
}

export async function detect(file: File, signal: AbortSignal, expected: Provenance) {
  return checkVersions(parseScene(await request('/analyze/image', upload(file, file.name), signal, expected)), expected)
}

export type SourceFrame = {
  episode_id: string
  source: string
  frame_id: number
  source_timestamp_s: number
  clock_domain: 'media'
  reset: boolean
  strict_session: true
}

export async function analyzeFrame(image: Blob, meta: SourceFrame, signal: AbortSignal, expected: Provenance) {
  const form = upload(image, 'frame.jpg')
  form.append('metadata', JSON.stringify(meta))
  const scene = checkVersions(parseScene(await request('/analyze/frame', form, signal, expected)), expected)
  if (scene.frame.episode_id !== meta.episode_id || scene.frame.source !== meta.source ||
      scene.frame.frame_id !== meta.frame_id || scene.timing?.clock_domain !== 'media' ||
      Math.abs((scene.timing?.source_timestamp_s ?? -1) - meta.source_timestamp_s) > .000001) {
    throw new Error('API trả nhầm phiên, frame hoặc mốc thời gian.')
  }
  return scene
}

export async function classify(file: File, kind: 'sign' | 'light', signal: AbortSignal, expected: Provenance): Promise<Classification> {
  const value = await request('/predict/' + kind, upload(file, file.name), signal, expected)
  if (!object(value) || !hash(value.sha256) || value.sha256 !== expected.hashes[kind] ||
      (value.model_id ?? value.model) !== expected.model_versions[0]) throw new ContractError('Kết quả phân loại khác model trong registry.')
  if (kind === 'sign' && (!str(value.model_id) || !Array.isArray(value.predictions) ||
      !value.predictions.every(row => object(row) && id(row.class_id) && str(row.label) && score(row.score)))) {
    throw new Error('Kết quả phân loại biển báo không hợp lệ.')
  }
  if (kind === 'light' && (!str(value.model) || !object(value.prediction) || !score(value.prediction.score) ||
      !label(value.prediction.label) || !str(value.prediction.raw_label) || !str(value.prediction.status))) {
    throw new Error('Kết quả phân loại đèn không hợp lệ.')
  }
  return value as Classification
}

export async function getSampleFile(item: Sample, signal: AbortSignal) {
  const response = await fetch(item.url, { signal })
  if (!response.ok) throw new Error('Không mở được ảnh mẫu local.')
  const blob = await response.blob()
  return new File([blob], item.id + (blob.type === 'image/jpeg' ? '.jpg' : '.png'), { type: blob.type })
}
