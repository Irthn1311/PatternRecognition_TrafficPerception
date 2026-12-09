import { useEffect, useState } from 'react'
import { Camera, CircleStop, Download, Maximize2, Pause, Play, Radio, RotateCcw } from 'lucide-react'
import { object, parseScene, type Provenance, type Scene } from './api'
import { Empty, ErrorNotice, Inspector, PictureStage, numberLabel, type Picture } from './Panels'
import './live.css'

type FrameRef = {
  packet_id: string; world_episode: string; scene: string; capture_seq: number
  sim_time_s: number; source_monotonic_s: number; sha256: string
  clock_domain?: 'media' | 'host_monotonic'
}
type Bridge = {
  state: string; scene: string | null; episode: string | null
  error: string | null; api: { status: string; instance_id?: string; detail?: string }
  telemetry: { sim_time_s: number; speed_mps: number; applied_action: number[]; controller: string
    route_m?: number; travelled_m?: number; progress?: number; outcome?: string | null
    decision?: { reason: string; stop_label?: string | null; light_label?: string | null } } | null
  spectator?: { packet_id: string; view: string } | null
  view?: string; drive_mode?: string
  counts: Record<string, number>; camera: FrameRef | null; latest: FrameRef | null; review: FrameRef[]
  pending: number; inflight: number; cache_payload_bytes: number
  last_command: { id: number; status: string } | null
}
type Result = { frame: FrameRef; response: Scene; model: Provenance; capture_response_ms: number }
const phases: Record<string, string> = {
  idle: 'Chưa chạy', starting: 'Đang dựng cảnh', running: 'Đang chạy', paused: 'Đang tạm dừng',
  stopping: 'Đang dừng', ended: 'Đã hết tuyến', error: 'Lỗi mô phỏng',
}
const sceneNames: Record<string, string> = {
  S01: 'Đường thẳng · biển STOP', S02: 'Giao lộ · đèn tín hiệu', S03: 'Giao thông hỗn hợp',
  J01: 'Hành trình · hai giao lộ',
}
const views = { chase: 'Sau xe', driver: 'Tài xế', hood: 'Nắp ca-pô', overhead: 'Sơ đồ từ trên' }
const reasons: Record<string, string> = {
  api_wait: 'Đang chờ phản hồi M2-F', route_following: 'Theo tuyến mô phỏng',
  stop_approach: 'Giảm tốc gần vạch STOP', stop_unknown_hold: 'Giữ phanh · chưa xác nhận biển STOP',
  stop_observed_brake: 'Phanh sau khi nhận dạng STOP', stop_observed_release: 'Rời vạch sau khi dừng hẳn',
  signal_approach: 'Giảm tốc gần tín hiệu', signal_unknown_hold: 'Giữ phanh · chưa xác nhận tín hiệu',
  signal_observed_red: 'Giữ phanh · nhận dạng đèn đỏ', signal_observed_yellow: 'Giữ phanh · nhận dạng đèn vàng',
  signal_observed_green: 'Tiếp tục · nhận dạng đèn xanh',
}
const packet = /^[a-f0-9]{32}-[0-9]{1,9}$/
const digest = /^[a-f0-9]{64}$/
const validFrame = (value: unknown): value is FrameRef => object(value) &&
  typeof value.packet_id === 'string' && packet.test(value.packet_id) &&
  typeof value.sha256 === 'string' && digest.test(value.sha256) &&
  typeof value.world_episode === 'string' && typeof value.scene === 'string' &&
  typeof value.capture_seq === 'number' && typeof value.sim_time_s === 'number' &&
  typeof value.source_monotonic_s === 'number'

async function bridgeJson(path: string, signal: AbortSignal, body?: object): Promise<unknown> {
  const response = await fetch('/sim-live/' + path, { signal, cache: 'no-store',
    ...(body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) })
  if (!response.ok) {
    if (response.status === 409) throw new Error('Thao tác chưa khả dụng. Chờ trạng thái mô phỏng cập nhật.')
    if (response.status === 410) throw new Error('Khung hình đã rời bộ nhớ xem lại.')
    throw new Error('Cầu nối MetaDrive hiện chưa phản hồi.')
  }
  return response.json()
}

function parseStatus(value: unknown): Bridge {
  if (!object(value) || typeof value.state !== 'string' || !(value.state in phases) ||
      !object(value.api) || !object(value.counts) || !Array.isArray(value.review) ||
      value.review.length > 60 || !value.review.every(validFrame) ||
      (value.latest !== null && !validFrame(value.latest)) ||
      (value.camera !== null && !validFrame(value.camera))) throw new Error('Sai định dạng trạng thái MetaDrive.')
  return value as Bridge
}

function parseResult(value: unknown, wanted: FrameRef): Result {
  if (!object(value) || !validFrame(value.frame) || value.frame.packet_id !== wanted.packet_id ||
      value.frame.sha256 !== wanted.sha256 || !object(value.model) || typeof value.capture_response_ms !== 'number') {
    throw new Error('Kết quả không khớp ảnh đã chọn.')
  }
  const response = parseScene(value.response)
  const clock = wanted.clock_domain ?? 'host_monotonic'
  if (response.width !== 640 || response.height !== 360 ||
      response.timing?.source_timestamp_s !== (clock === 'media' ? wanted.sim_time_s : wanted.source_monotonic_s) ||
      response.timing.clock_domain !== clock || value.model.profile !== 'm2f' ||
      value.model.device !== 'cuda' || typeof value.model.instance_id !== 'string' ||
      JSON.stringify(response.model_versions) !== JSON.stringify(value.model.model_versions)) {
    throw new Error('Kết quả không khớp camera live hoặc phiên M2-F CUDA.')
  }
  return { frame: value.frame, model: value.model as Provenance, response, capture_response_ms: value.capture_response_ms }
}

function save(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function LiveSimulation({ journey = false }: { journey?: boolean }) {
  const [bridge, setBridge] = useState<Bridge | null>(null)
  const [fault, setFault] = useState('')
  const [actionError, setActionError] = useState('')
  const [scene, setScene] = useState(journey ? 'J01' : 'S01')
  const [mode, setMode] = useState('observe')
  const [command, setCommand] = useState<number | null>(null)
  const [camera, setCamera] = useState<{ url: string; packet: string; view?: string } | null>(null)
  const [shown, setShown] = useState<{ result: Result; picture: Picture } | null>(null)
  const [review, setReview] = useState<string | null>(null)
  const [selected, select] = useState<number | null>(null)
  const [hovered, hover] = useState<number | null>(null)
  const selection = { selected, hovered, select, hover }

  useEffect(() => {
    const controller = new AbortController()
    let timer: number
    let image: { url: string; marker: string } | undefined
    let lastTime = 0
    async function poll() {
      try {
        const status = parseStatus(await bridgeJson('status', controller.signal))
        if (controller.signal.aborted) return
        setBridge(status)
        setFault('')
        if (status.last_command) setCommand(id => id !== null && id <= status.last_command!.id ? null : id)
        const journeyActive = status.scene === 'J01'
        const spectator = status.spectator
        const marker = journeyActive ? spectator?.packet_id : status.camera?.sha256
        if (marker && performance.now() >= lastTime && marker !== image?.marker) {
          const data = await fetch(journeyActive ? '/sim-live/spectator' : '/sim-live/camera',
            { signal: controller.signal, cache: 'no-store' })
          const key = data.headers.get('X-M4-Packet')
          const hash = data.headers.get('ETag')?.replaceAll('"', '')
          if (data.ok && key && (journeyActive ? key === marker : packet.test(key)) && hash && digest.test(hash)) {
            const bytes = await data.blob()
            if (bytes.type !== 'image/jpeg' || bytes.size > 256 * 1024) throw new Error('Camera trả về dữ liệu không hợp lệ.')
            if (controller.signal.aborted) return
            const previous = image
            image = { url: URL.createObjectURL(bytes), marker: journeyActive ? key : hash }
            setCamera({ url: image.url, packet: key, view: journeyActive ? spectator?.view : undefined })
            if (previous) URL.revokeObjectURL(previous.url)
          }
          lastTime = performance.now() + 180
        } else if (!marker && image) {
          URL.revokeObjectURL(image.url)
          image = undefined
          setCamera(null)
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          setFault(err instanceof Error ? err.message : 'Cầu nối MetaDrive chưa phản hồi.')
          setCommand(null)
        }
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(poll, document.hidden ? 1500 : 250)
      }
    }
    void poll()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
      if (image) URL.revokeObjectURL(image.url)
    }
  }, [])

  const latest = bridge?.latest
  const reviewed = bridge?.review.find(item => item.packet_id === review)
  const focused = review ? reviewed : latest
  const requested = focused?.packet_id
  const requestedDigest = focused?.sha256
  const requestSource = focused?.source_monotonic_s
  const requestClock = focused?.clock_domain
  const requestTime = focused?.sim_time_s
  useEffect(() => {
    if (!requested || !requestedDigest || requestSource === undefined) return
    const controller = new AbortController()
    async function load() {
      try {
        const data = await bridgeJson('result/' + requested, controller.signal)
        if (!object(data) || !validFrame(data.frame) || data.frame.packet_id !== requested ||
            data.frame.sha256 !== requestedDigest || data.frame.source_monotonic_s !== requestSource ||
            data.frame.clock_domain !== requestClock || data.frame.sim_time_s !== requestTime) {
          throw new Error('Cầu nối trả về sai khung hình.')
        }
        const result = parseResult(data, data.frame)
        const jpeg = await fetch('/sim-live/frame/' + requested, { signal: controller.signal, cache: 'no-store' })
        if (!jpeg.ok || jpeg.headers.get('ETag') !== '"' + requestedDigest + '"') {
          throw new Error('Ảnh đã rời bộ nhớ hoặc không khớp kết quả.')
        }
        const image = await jpeg.blob()
        const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', await image.arrayBuffer()))]
          .map(byte => byte.toString(16).padStart(2, '0')).join('')
        if (image.type !== 'image/jpeg' || image.size > 256 * 1024 || hash !== requestedDigest) {
          throw new Error('Checksum ảnh không khớp kết quả.')
        }
        if (!controller.signal.aborted) {
          setActionError('')
          setShown({ result, picture: { url: URL.createObjectURL(image),
            width: result.response.width, height: result.response.height, name: requested! } })
          select(null)
          hover(null)
        }
      } catch (err) {
        if (!controller.signal.aborted) setActionError(err instanceof Error ? err.message : 'Không tải được khung hình.')
      }
    }
    void load()
    return () => controller.abort()
  }, [requested, requestedDigest, requestSource, requestClock, requestTime])
  useEffect(() => {
    const url = shown?.picture.url
    return () => { if (url) URL.revokeObjectURL(url) }
  }, [shown])

  const parsed = shown?.result
  const result = parsed?.response
  const rows = result?.detections.map((row, index) => ({ row, index })) ?? []
  const historic = !!parsed && (bridge?.episode !== parsed.frame.world_episode ||
    bridge?.api.instance_id !== parsed.model.instance_id || !!fault)
  const state = bridge?.state ?? 'idle'
  const busy = !!fault || !bridge || command !== null || state === 'starting' || state === 'stopping'
  const canStart = ['idle', 'ended', 'error'].includes(state)
  const viewFrames = (bridge?.review ?? []).slice().reverse()
  const isJourney = (canStart ? scene : bridge?.scene) === 'J01'
  const telemetry = bridge?.telemetry
  const currentCamera = isJourney && camera?.view !== bridge?.view ? null : camera
  async function sendAction(action: string, view?: string) {
    setActionError('')
    setCommand(-1)
    try {
      const body = action === 'start' ? { action, scene, ...(scene === 'J01' && { mode }) } :
        action === 'view' ? { action, view } : { action }
      const reply = await bridgeJson('command', AbortSignal.timeout(2500), body)
      if (!object(reply) || typeof reply.command_id !== 'number') throw new Error('Không nhận được mã lệnh.')
      setCommand(reply.command_id)
    } catch (err) {
      setCommand(null)
      setActionError(err instanceof Error ? err.message : 'Không thể gửi lệnh.')
    }
  }
  async function exportResults(format: 'json' | 'jsonl') {
    try {
      const data = await bridgeJson('export', AbortSignal.timeout(5000))
      if (!Array.isArray(data) || data.length > 60) throw new Error('Bộ nhớ xem lại trả về không đúng định dạng.')
      const text = format === 'json' ? JSON.stringify(data, null, 2) : data.map(row => JSON.stringify(row)).join('\n') + '\n'
      save(new Blob([text], { type: 'application/' + format }), 'metadrive-live.' + format)
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Không thể xuất kết quả.')
    }
  }

  return <section className="live-lab" aria-label="MetaDrive trực tiếp">
    <div className="live-toolbar">
      <div className="live-controls">
        <label htmlFor="live-scene">Cảnh</label>
        <select id="live-scene" value={!canStart && bridge?.scene ? bridge.scene : scene}
          disabled={busy || !canStart} onChange={e => setScene(e.target.value)}>
          {Object.entries(sceneNames).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
        </select>
        {isJourney && <label className="journey-mode">Chế độ <select disabled={busy || !canStart}
          value={canStart ? mode : bridge?.drive_mode ?? mode} onChange={event => setMode(event.target.value)}>
          <option value="observe">Quan sát theo tuyến</option>
          <option value="synchronous">Điều khiển đồng bộ từ M2-F</option>
        </select></label>}
        <button className="button compact primary" disabled={busy || !(canStart || state === 'paused')}
          onClick={() => void sendAction(state === 'paused' ? 'resume' : 'start')}>
          <Play size={15}/>{state === 'paused' ? 'Tiếp tục' : 'Bắt đầu'}
        </button>
        <button className="button compact" disabled={busy || state !== 'running'}
          onClick={() => void sendAction('pause')}><Pause size={15}/>Tạm dừng</button>
        <button className="button compact" disabled={busy || !['running', 'paused', 'ended'].includes(state)}
          onClick={() => void sendAction('reset')}><RotateCcw size={15}/>Chạy lại</button>
        <button className="button compact" disabled={busy || state === 'idle'}
          onClick={() => void sendAction('stop')}><CircleStop size={15}/>Dừng</button>
      </div>
      {isJourney && <div className="journey-status">
        <progress value={telemetry?.progress ?? 0} max={1} aria-label="Tiến độ hành trình"/>
        <span>{Math.round(telemetry?.travelled_m ?? 0)} / {Math.round(telemetry?.route_m ?? 165)} m</span>
        {telemetry?.decision && <strong>{reasons[telemetry.decision.reason] ?? telemetry.decision.reason}</strong>}
        {telemetry?.outcome && <strong>{telemetry.outcome === 'collision' ? 'Đã va chạm' :
          telemetry.outcome === 'completed' ? 'Đã đến đích' : 'Tuyến đã kết thúc'}</strong>}
      </div>}
      <div className="live-status" role="status">
        <span className="pill"><Radio size={14}/>{fault ? 'Cầu nối ngoại tuyến' : bridge ? phases[state] : 'Đang kết nối'}</span>
        <span className="pill" title={bridge?.api.instance_id ?? bridge?.api.detail}>
          {bridge?.api.status === 'ready' ? 'M2-F · CUDA · FP32' : 'M2-F CUDA chưa sẵn sàng'}
        </span>
        {bridge?.telemetry && <>
          <span>{numberLabel(bridge.telemetry.speed_mps * 3.6)} km/h</span>
          <span>{numberLabel(bridge.telemetry.sim_time_s)} s mô phỏng</span>
          <span>{bridge.telemetry.applied_action[1] < 0 ? 'Phanh' : 'Ga'} {Math.abs(bridge.telemetry.applied_action[1]).toFixed(2)}</span>
        </>}
      </div>
    </div>
    {fault && <ErrorNotice message="Không kết nối được MetaDrive. Có thể tiếp tục bằng bản ghi RGB."/>}
    {(actionError || bridge?.error) && <ErrorNotice message={actionError || bridge!.error!}/>}
    <div className={'live-workspace' + (isJourney ? ' journey-workspace' : '')}>
      <div className="live-views">
        <section className="live-source">
          <header><span><Camera size={16}/> {isJourney ? 'Góc quan sát' : 'Camera hiện tại'}</span>
            {isJourney && currentCamera && <button className="button compact" aria-label="Mở rộng góc quan sát"
              onClick={event => { void event.currentTarget.closest('section')?.requestFullscreen().catch(() => undefined) }}>
              <Maximize2 size={13}/></button>}
            {currentCamera && !isJourney && <code>#{currentCamera.packet.split('-').at(-1)}</code>}</header>
          {isJourney && <div className="spectator-controls" role="group" aria-label="Góc quan sát">{Object.entries(views).map(([id, name]) =>
            <button key={id} className="button compact" aria-pressed={bridge?.view === id}
              disabled={busy || !['running', 'paused', 'ended'].includes(state)}
              onClick={() => void sendAction('view', id)}>{name}</button>)}</div>}
          <div className="live-camera">
            {currentCamera ? <img src={currentCamera.url} alt={currentCamera.view === 'overhead' ?
              'Sơ đồ tuyến và vị trí actor trong mô phỏng' : 'Camera RGB hiện tại của MetaDrive'} width="640" height="360"/> :
              <Empty title="Chưa có ảnh camera" hint="Chọn cảnh và bắt đầu mô phỏng."/>}
          </div>
        </section>
        <section className="live-analysis">
          <header><span><Radio size={16}/> {review ? 'Khung hình xem lại' : 'Khung hình đã phân tích'}</span>
            {parsed && <code>#{parsed.frame.capture_seq} · {parsed.frame.scene}</code>}</header>
          <PictureStage input={shown?.picture ?? null} rows={rows} selection={selection} canExport compactLabels
            placeholder="Đang chờ khung hình phân tích" title="Ảnh đúng thời điểm nhận dạng"/>
          {parsed && <div className="live-timing">
            <span>{numberLabel(parsed.capture_response_ms)} ms từ chụp đến phản hồi</span>
            <span>{numberLabel(parsed.frame.sim_time_s)} s mô phỏng</span>
            <span className={result?.timing?.stale_for_fusion ? 'live-stale' : ''}>
              {parsed.frame.clock_domain === 'media' ? 'Kết quả tại tick đồng bộ' :
                result?.timing?.stale_for_fusion ? 'Quá 350 ms · chỉ hiển thị nhận dạng từng ảnh' : 'Trong cửa sổ hợp nhất'}
            </span>
          </div>}
        </section>
        <section className="live-review">
          <div className="live-controls">
            <label htmlFor="live-review">Lịch sử khung đã phân tích</label>
            <select id="live-review" value={reviewed?.packet_id ?? ''} onChange={e => setReview(e.target.value || null)}>
              <option value="">Theo kết quả mới nhất</option>
              {viewFrames.map(item => <option key={item.packet_id} value={item.packet_id}>
                {item.scene} · #{item.capture_seq} · {item.sim_time_s.toFixed(1)} s · {item.world_episode.slice(0, 6)}
              </option>)}
            </select>
            <button className="button compact" disabled={!viewFrames.length || !!fault}
              onClick={() => void exportResults('json')}><Download size={15}/>JSON</button>
            <button className="button compact" disabled={!viewFrames.length || !!fault}
              onClick={() => void exportResults('jsonl')}><Download size={15}/>JSONL</button>
          </div>
          {review && !reviewed && <p role="status">Khung đã chọn đã rời bộ nhớ. Chọn một khung khác để xem lại.</p>}
        </section>
      </div>
      <Inspector result={result ?? null} frame={shown?.picture ?? null} rows={rows}
        selection={selection} origin={parsed?.model} historical={historic}>
        {parsed && <details className="live-provenance">
          <summary>Nguồn ảnh và model</summary>
          <dl>
            <dt>World episode</dt><dd>{parsed.frame.world_episode}</dd>
            <dt>API instance</dt><dd>{parsed.model.instance_id}</dd>
            <dt>SHA-256 ảnh</dt><dd>{parsed.frame.sha256}</dd>
          </dl>
        </details>}
      </Inspector>
    </div>
    <footer className="live-status">
      <span>{isJourney ? bridge?.drive_mode === 'synchronous' ?
        'Tay lái theo tuyến · ga/phanh theo nhận dạng và hình học vạch' :
        'Tay lái và tốc độ theo tuyến mô phỏng' : 'Level A · nhận dạng không điều khiển xe'}</span>
      <span>Chụp {bridge?.counts.captured ?? '—'} · phân tích {bridge?.counts.accepted ?? '—'} · bỏ qua {bridge?.counts.pending_overwritten ?? '—'}</span>
      <span>Hàng đợi {bridge?.pending ?? '—'}/1 · đang xử lý {bridge?.inflight ?? '—'}/1</span>
    </footer>
  </section>
}
